import csv
import json
import re
import time
from pathlib import Path

import chromadb
import numpy as np
import pymupdf
from docx import Document
from rank_bm25 import BM25Okapi

from src.embeddings import create_embedding, create_embeddings
from src.language import detect_language
from src.local_llm import generate_local
from src.cloud_llm import generate_cloud
from src.privacy import detect_pii, find_pii_entities
from src.masking import mask, mask_texts, unmask
from src.router import NOT_FOUND_MESSAGES, LOCAL_MODEL
from src.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    LOCAL_MAX_CHUNKS,
    LOCAL_MAX_CHUNKS_COMPLEX,
    BATCH_SIZE,
    RELEVANCE_THRESHOLD,
    RELATIVE_MARGIN,
    DEFAULT_SENSITIVITY,
    HYBRID_RETRIEVAL,
    RETRIEVAL_CANDIDATES,
    RRF_K,
    VECTOR_WEIGHT,
    KEYWORD_WEIGHT,
    BM25_MIN_SCORE,
    BM25_STRONG_SCORE,
)

DOCUMENTS_DIR = Path("data/documents")
LABELS_FILE = Path("data/document_labels.json")
MANIFEST_FILE = Path("data/corpus_manifest.csv")
VECTORSTORE_DIR = "vectorstore"
BM25_INDEX_FILE = Path(VECTORSTORE_DIR) / "bm25_index.json"

COLLECTION_NAME = "enterprise_knowledge"
COLLECTION_META = {"hnsw:space": "cosine"}

# Sensitivity labels, from least to most sensitive.
SENSITIVITY_LEVELS = ["public", "internal", "confidential"]

client = chromadb.PersistentClient(path=VECTORSTORE_DIR)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME, metadata=COLLECTION_META
)


# --------------------------------------------------
# TEXT EXTRACTION
# --------------------------------------------------

# Invisible direction marks. Some PDFs (the GitLab Code of Conduct) wrap
# every word in them and leave out the spaces between words.
BIDI_MARKS = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069]")


def clean_pdf_text(text: str) -> str:
    """PDF често има еден збор по ред; споиме преломи во празно место."""
    text = BIDI_MARKS.sub("", text.replace("\u202c\u202d", " "))
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def is_garbled(text: str, max_bad: float = 0.25) -> bool:
    """Расипан PDF текст: многу знаци надвор од латиница и кирилица."""
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 20:
        return False
    good = sum(1 for c in letters if c.isascii() or "\u0400" <= c <= "\u04FF")
    return (1 - good / len(letters)) > max_bad


def is_low_quality_chunk(chunk: str) -> bool:
    """Распарчени табели: зборови сечени на половина => кратка просечна должина."""
    words = chunk.split()
    if not words:
        return True
    return sum(len(w) for w in words) / len(words) < 3.5


def extract_text(file_path: Path) -> list[dict]:
    suffix = file_path.suffix.lower()
    pages = []

    if suffix in (".txt", ".md"):
        pages.append({"text": file_path.read_text(encoding="utf-8"), "page": None})

    elif suffix == ".pdf":
        with pymupdf.open(file_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = clean_pdf_text(page.get_text("text"))
                if text and is_garbled(text):
                    print(f"SKIPPED garbled page {page_number} in {file_path.name}", flush=True)
                    continue
                if text:
                    pages.append({"text": text, "page": page_number})

    elif suffix == ".docx":
        doc = Document(file_path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        table_texts = []
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                table_texts.append(" | ".join(cells))
        parts = paragraphs + table_texts
        if parts:
            pages.append({"text": "\n".join(parts), "page": None})

    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    return pages


# --------------------------------------------------
# CHUNKING (по членови/реченици, не по знаци)
# --------------------------------------------------

ARTICLE_HEADING = re.compile(r"(?:Член|Article)\s+(\d+)")


def _split_units(text: str, size: int) -> list[str]:
    units = []
    for section in re.split(r"(?=(?:Член|Article)\s+\d+)", text):
        for sentence in re.split(r"(?<=[.!?;])\s+|\n+", section):
            sentence = sentence.strip()
            while len(sentence) > size:          # многу долга "реченица"
                cut = sentence.rfind(" ", 0, size)
                cut = cut if cut > 0 else size
                units.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                units.append(sentence)
    return units


def _overlap_tail(text: str, overlap: int) -> str:
    tail = text[-overlap:]
    space = tail.find(" ")
    return tail[space + 1:] if space != -1 else tail


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks, current = [], ""

    for unit in _split_units(text, size):
        if current and len(current) + len(unit) + 1 > size:
            chunks.append(current)
            current = _overlap_tail(current, overlap) + " " + unit
        else:
            current = f"{current} {unit}".strip()

    if current.strip():
        chunks.append(current)

    return chunks


def chunk_articles(chunk: str, current_article: str = "") -> tuple[list[str], str, str]:
    """
    Article numbers of a chunk. Chunks rarely start exactly at a heading
    (overlap, section titles), so returns:
    - every "Член N" / "Article N" heading in the chunk,
    - the article it continues from the previous chunks ("" if none),
    - the article still open at its end, for the next chunk.
    """
    headings = list(dict.fromkeys(ARTICLE_HEADING.findall(chunk)))
    continued = current_article if current_article not in headings else ""
    last = ARTICLE_HEADING.findall(chunk)[-1] if headings else current_article
    return headings, continued, last


# --------------------------------------------------
# SENSITIVITY LABELS
# --------------------------------------------------

def load_document_labels(labels_file: Path = LABELS_FILE) -> dict:
    if not labels_file.exists():
        return {}
    labels = json.loads(labels_file.read_text(encoding="utf-8"))
    for name, label in labels.items():
        if label not in SENSITIVITY_LEVELS:
            raise ValueError(f"Invalid sensitivity '{label}' for {name} in {labels_file}")
    return labels


def get_document_sensitivity(filename: str, labels: dict | None = None) -> str:
    if labels is None:
        labels = load_document_labels()
    return labels.get(filename, DEFAULT_SENSITIVITY)


def chunk_sensitivity(text: str, document_sensitivity: str) -> str:
    """A chunk with PII is confidential, whatever its document's label."""
    if detect_pii(text)["contains_pii"]:
        return "confidential"
    return document_sensitivity


def get_chunk_sensitivity(metadata: dict) -> str:
    # Chunks indexed before labels existed have no "sensitivity" field,
    # so fall back to the label of their file.
    return metadata.get("sensitivity") or get_document_sensitivity(
        metadata.get("source", "")
    )


def max_sensitivity(metadatas: list[dict]) -> str:
    """Highest sensitivity among the chunks; "" when there are none."""
    levels = [get_chunk_sensitivity(m) for m in metadatas if isinstance(m, dict)]
    if not levels:
        return ""
    return max(levels, key=SENSITIVITY_LEVELS.index)


# --------------------------------------------------
# DOCUMENT TYPES
# --------------------------------------------------

# How each doc_type is named in the context header the model sees.
DOC_TYPE_LABELS = {
    "mk": {"company_policy": "политика на компанијата", "law": "закон",
           "regulation": "пропис", "guidance": "насоки"},
    "en": {"company_policy": "company policy", "law": "law",
           "regulation": "regulation", "guidance": "guidance"},
}


def load_doc_types(manifest_file: Path = MANIFEST_FILE) -> dict:
    """
    {filename: doc_type} from the corpus manifest: "company_policy",
    "law", "regulation" (collective agreement) or "guidance" (regulator).
    """
    if not manifest_file.exists():
        return {}
    with manifest_file.open(newline="", encoding="utf-8") as f:
        return {row["filename"]: row["doc_type"] for row in csv.DictReader(f)}


def load_documents():
    documents = []
    supported = {".txt", ".md", ".pdf", ".docx"}
    labels = load_document_labels()
    doc_types = load_doc_types()

    for file_path in sorted(DOCUMENTS_DIR.iterdir()):
        if not file_path.is_file() or file_path.suffix.lower() not in supported:
            continue

        document_sensitivity = get_document_sensitivity(file_path.name, labels)
        doc_type = doc_types.get(file_path.name, "unknown")

        chunk_index = 0
        current_article = ""
        for page_info in extract_text(file_path):
            for chunk in chunk_text(page_info["text"]):
                articles, continued, current_article = chunk_articles(chunk, current_article)
                if is_low_quality_chunk(chunk):
                    continue
                documents.append({
                    "id": f"{file_path.stem}_{page_info['page'] or 'all'}_{chunk_index}",
                    "text": chunk,
                    "source": file_path.name,
                    "page": page_info["page"],
                    "sensitivity": chunk_sensitivity(chunk, document_sensitivity),
                    "doc_type": doc_type,
                    "articles": ",".join(articles),
                    "continues_article": continued,
                })
                chunk_index += 1

    return documents


# --------------------------------------------------
# KEYWORD INDEX (BM25)
# --------------------------------------------------

# Function words that would otherwise match almost every chunk.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "the", "to", "what",
    "when", "where", "which", "who", "whom", "with", "i", "me", "my", "we",
    "our", "you", "your", "can", "this", "that", "there", "have", "has",
    "а", "во", "да", "дали", "до", "е", "за", "и", "или", "кој", "која", "кое",
    "кои", "кога", "кому", "колку", "како", "каде", "на", "не", "од", "по",
    "при", "се", "со", "ќе", "ги", "го", "ја", "ли", "што",
}

# Words are cut to this many letters, a crude stemmer for both
# languages: "инцидент"/"инцидентот", "expense"/"expenses".
STEM_LENGTH = 6


def tokenize(text: str) -> list[str]:
    """Lowercase words without punctuation; works for Cyrillic and Latin."""
    text = text.lower()
    text = re.sub(r"(?<=\d)[., ](?=\d{3}\b)", "", text)   # 5,000 -> 5000
    tokens = []
    for word in re.findall(r"[^\W_]+", text):
        if word in STOPWORDS:
            continue
        tokens.append(word if word.isdigit() else word[:STEM_LENGTH])
    return tokens


_keyword_cache = {"mtime": None, "index": None}


def save_keyword_index(documents: list[dict], path: Path | None = None):
    path = path or BM25_INDEX_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "ids": [d["id"] for d in documents],
        "tokens": [tokenize(d["text"]) for d in documents],
        "articles": [d.get("articles", "") for d in documents],
        "continues_article": [d.get("continues_article", "") for d in documents],
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    _keyword_cache["mtime"] = None


def load_keyword_index(path: Path | None = None) -> dict | None:
    """
    The BM25 index of the indexed chunks, rebuilt from the saved tokens.
    A vector store indexed before hybrid retrieval has no index file,
    so one is built from its chunks (without article numbers).
    """
    path = path or BM25_INDEX_FILE
    if not path.exists():
        stored = collection.get(include=["documents", "metadatas"])
        if not stored["ids"]:
            return None
        save_keyword_index([
            {"id": i, "text": t, **(m or {})}
            for i, t, m in zip(stored["ids"], stored["documents"], stored["metadatas"])
        ], path)

    mtime = (str(path), path.stat().st_mtime_ns)
    if _keyword_cache["mtime"] != mtime:
        data = json.loads(path.read_text(encoding="utf-8"))
        # BM25Okapi cannot handle a chunk without tokens.
        data["bm25"] = BM25Okapi([tokens or [""] for tokens in data["tokens"]])
        data["token_sets"] = [set(tokens) for tokens in data["tokens"]]
        _keyword_cache.update(mtime=mtime, index=data)
    return _keyword_cache["index"]


# --------------------------------------------------
# INDEXING (batch + напредок)
# --------------------------------------------------

EMBED_ATTEMPTS = 3
EMBED_RETRY_SECONDS = 5


def embed_batch(texts: list[str]) -> list[list[float]]:
    """
    Embeddings for one batch, retried: a dropped Ollama connection in the
    middle of a long indexing run must not lose the whole run.
    """
    for attempt in range(1, EMBED_ATTEMPTS + 1):
        try:
            return create_embeddings(texts)
        except Exception as error:
            if attempt == EMBED_ATTEMPTS:
                raise
            print(f"Embedding failed ({error}); retry {attempt}/{EMBED_ATTEMPTS - 1}", flush=True)
            time.sleep(EMBED_RETRY_SECONDS * attempt)


def index_counts() -> dict[str, int]:
    """{source file: number of indexed chunks}."""
    stored = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for metadata in stored["metadatas"]:
        source = (metadata or {}).get("source", "")
        counts[source] = counts.get(source, 0) + 1
    return dict(sorted(counts.items()))


def index_documents():
    """
    Rebuild the index. Every chunk is embedded before the old index is
    touched, so a failed run leaves the previous index as it was instead
    of a half-built one.
    """
    global collection

    documents = load_documents()
    total = len(documents)
    print(f"Total chunks to embed: {total}", flush=True)

    start = time.perf_counter()
    embeddings = []
    for i in range(0, total, BATCH_SIZE):
        embeddings.extend(embed_batch([d["text"] for d in documents[i:i + BATCH_SIZE]]))
        done = min(i + BATCH_SIZE, total)
        elapsed = time.perf_counter() - start
        print(f"Embedded {done}/{total} ({elapsed:.0f}s)", flush=True)

    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    # An old keyword index must not outlive the chunks it describes.
    BM25_INDEX_FILE.unlink(missing_ok=True)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, metadata=COLLECTION_META
    )
    for i in range(0, total, BATCH_SIZE):
        batch = documents[i:i + BATCH_SIZE]
        collection.add(
            ids=[d["id"] for d in batch],
            documents=[d["text"] for d in batch],
            embeddings=embeddings[i:i + BATCH_SIZE],
            metadatas=[
                {"source": d["source"], "page": d["page"] or 0,
                 "sensitivity": d["sensitivity"], "doc_type": d["doc_type"],
                 "articles": d["articles"],
                 "continues_article": d["continues_article"]}
                for d in batch
            ],
        )

    save_keyword_index(documents)

    expected = {d["source"] for d in documents}
    counts = index_counts()
    missing = sorted(expected - set(counts))
    if missing or sum(counts.values()) != total:
        raise RuntimeError(
            f"Index incomplete: {sum(counts.values())}/{total} chunks, missing {missing}"
        )
    print(f"Indexed {total} chunks from {len(counts)} documents.")


# --------------------------------------------------
# RETRIEVAL
# --------------------------------------------------

CHROMA_KEYS = ["documents", "metadatas", "distances", "ids"]
# Per-chunk fields hybrid retrieval adds to the Chroma result.
HYBRID_KEYS = ["methods", "keyword_scores", "article_match"]

QUESTION_ARTICLE = re.compile(r"\b(?:член\w*|чл\.|article|art\.)\s*(\d+)", re.IGNORECASE)


def question_article(question: str) -> str:
    """The article number a question asks about, "" if none."""
    match = QUESTION_ARTICLE.search(question)
    return match.group(1) if match else ""


ARTICLE_START_MATCH = 3      # the first "Член" heading in the chunk is N
ARTICLE_HEADING_MATCH = 2    # the chunk has the "Член N" heading further on
ARTICLE_CONTINUED_MATCH = 1  # the chunk continues article N


def article_matches(keyword_index: dict, article: str) -> dict[str, int]:
    """Chunks of the given article, with how strongly they match."""
    matches = {}
    if not article:
        return matches
    for chunk_id, headings, continued in zip(
        keyword_index["ids"], keyword_index["articles"],
        keyword_index.get("continues_article") or [""] * len(keyword_index["ids"]),
    ):
        headings = headings.split(",")
        if headings[0] == article:
            matches[chunk_id] = ARTICLE_START_MATCH
        elif article in headings:
            matches[chunk_id] = ARTICLE_HEADING_MATCH
        elif article == continued:
            matches[chunk_id] = ARTICLE_CONTINUED_MATCH
    return matches


def fuse_rankings(vector_ids: list[str], keyword_ids: list[str],
                  article_priority: dict[str, int] | None = None,
                  k: int = RRF_K, vector_weight: float | None = None,
                  keyword_weight: float | None = None) -> list[tuple[str, str]]:
    """
    Weighted Reciprocal Rank Fusion of the two rankings, as (id, method)
    pairs, best first. method is "vector", "keyword" or "both", or
    "article" for a chunk found only by its article number. Chunks in
    article_priority come first (higher priority first), in fused order.
    The weights default to VECTOR_WEIGHT and KEYWORD_WEIGHT.
    """
    article_priority = article_priority or {}
    weights = {
        "vector": VECTOR_WEIGHT if vector_weight is None else vector_weight,
        "keyword": KEYWORD_WEIGHT if keyword_weight is None else keyword_weight,
    }
    scores, found = {}, {}
    for method, ranking in (("vector", vector_ids), ("keyword", keyword_ids)):
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weights[method] / (k + rank)
            found.setdefault(chunk_id, set()).add(method)

    for chunk_id in sorted(article_priority):
        scores.setdefault(chunk_id, 0.0)
        found.setdefault(chunk_id, {"article"})

    # Stable sort: on equal scores the vector ranking decides.
    ranked = sorted(scores, key=lambda i: (-article_priority.get(i, 0), -scores[i]))
    return [(i, "both" if len(found[i]) == 2 else next(iter(found[i])))
            for i in ranked]


def cosine_distances(query: list[float], embeddings) -> list[float]:
    query = np.asarray(query, dtype=float)
    matrix = np.asarray(embeddings, dtype=float)
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    return (1 - matrix @ query / np.where(norms == 0, 1, norms)).tolist()


def retrieve_documents(question: str, n_results: int = TOP_K,
                       hybrid: bool | None = None):
    """
    The n_results best chunks for the question, best first.

    hybrid=None follows HYBRID_RETRIEVAL. Besides the Chroma fields the
    result has, per chunk, "methods" (vector / keyword / both / article),
    "keyword_scores" (BM25) and "article_match" (the chunk belongs to
    the "Член N" / "Article N" named in the question).
    """
    if hybrid is None:
        hybrid = HYBRID_RETRIEVAL

    count = collection.count()
    if count == 0:
        return {key: [[]] for key in CHROMA_KEYS + HYBRID_KEYS}

    query_embedding = create_embedding(question)
    n_candidates = max(n_results, RETRIEVAL_CANDIDATES) if hybrid else n_results

    vector = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_candidates, count),
        include=["documents", "metadatas", "distances"],
    )

    keyword_index = load_keyword_index() if hybrid else None
    if keyword_index is None:
        n = len(vector["ids"][0])
        return {
            **{key: vector[key] for key in CHROMA_KEYS},
            "methods": [["vector"] * n],
            "keyword_scores": [[0.0] * n],
            "article_match": [[False] * n],
        }

    chunks = {
        chunk_id: (document, metadata, distance)
        for chunk_id, document, metadata, distance in zip(
            vector["ids"][0], vector["documents"][0],
            vector["metadatas"][0], vector["distances"][0],
        )
    }

    question_tokens = tokenize(question)
    scores = keyword_index["bm25"].get_scores(question_tokens)
    keyword_scores = dict(zip(keyword_index["ids"], scores.tolist()))
    numbers = {token for token in question_tokens if token.isdigit()}
    has_number = {
        chunk_id for chunk_id, tokens in zip(keyword_index["ids"], keyword_index["token_sets"])
        if numbers & tokens
    }
    # Weak keyword matches are ignored (in a Macedonian question about
    # English documents they are all unrelated Macedonian chunks), but an
    # exact number from the question is always worth a candidate.
    keyword_ids = [
        chunk_id for chunk_id, score in
        sorted(keyword_scores.items(), key=lambda item: -item[1])
        if score > 0 and (score >= BM25_MIN_SCORE or chunk_id in has_number)
    ][:n_candidates]

    article_ids = article_matches(keyword_index, question_article(question))

    ranked = fuse_rankings(vector["ids"][0], keyword_ids, article_ids)[:n_results]

    # Chunks found only by keyword or article number have no distance yet.
    missing = [chunk_id for chunk_id, _ in ranked if chunk_id not in chunks]
    if missing:
        stored = collection.get(ids=missing, include=["documents", "metadatas", "embeddings"])
        distances = cosine_distances(query_embedding, stored["embeddings"])
        for chunk_id, document, metadata, distance in zip(
            stored["ids"], stored["documents"], stored["metadatas"], distances
        ):
            chunks[chunk_id] = (document, metadata, distance)

    ranked = [(chunk_id, method) for chunk_id, method in ranked if chunk_id in chunks]
    ids = [chunk_id for chunk_id, _ in ranked]

    return {
        "documents": [[chunks[i][0] for i in ids]],
        "metadatas": [[chunks[i][1] for i in ids]],
        "distances": [[chunks[i][2] for i in ids]],
        "ids": [ids],
        "methods": [[method for _, method in ranked]],
        "keyword_scores": [[keyword_scores.get(i, 0.0) for i in ids]],
        "article_match": [[i in article_ids for i in ids]],
    }


def filter_results(results: dict, threshold: float = RELEVANCE_THRESHOLD,
                   margin: float = RELATIVE_MARGIN,
                   strong_keyword: float = BM25_STRONG_SCORE) -> dict:
    """
    Праг + релативна маргина во однос на најдоброто парче.
    A chunk that fails them is still kept if it is a strong BM25 match
    or belongs to the article named in the question. The ranking order
    is kept, so the router still sees the top-ranked chunk first.
    """
    dists = (results.get("distances") or [[]])[0] or []
    n = len(dists)

    columns = {}
    for key in CHROMA_KEYS + HYBRID_KEYS:
        values = (results.get(key) or [[]])[0] or []
        # Results from before hybrid retrieval have no hybrid fields.
        columns[key] = values if len(values) == n else None

    keyword_scores = columns["keyword_scores"] or [0.0] * n
    article_match = columns["article_match"] or [False] * n

    best = min(dists) if dists else None
    keep = [
        i for i, d in enumerate(dists)
        if (d <= threshold and d <= best + margin)
        or keyword_scores[i] >= strong_keyword
        or article_match[i]
    ]

    filtered = {}
    for key in CHROMA_KEYS + HYBRID_KEYS:
        if columns[key] is not None:
            filtered[key] = [[columns[key][i] for i in keep]]
        elif key in CHROMA_KEYS:
            filtered[key] = [[]]
    return filtered


# --------------------------------------------------
# QUESTION ANSWERING
# --------------------------------------------------

SYSTEM_PROMPTS = {
    "mk": """Ти си асистент кој одговара на прашања за интерните документи на компанијата.

ЈАЗИК:
- Одговарај ИСКЛУЧИВО на стандарден македонски јазик, со кирилица.
- Не користи англиски, бугарски, српски или руски зборови и граматика.
- Контекстот може да е на англиски: преведи ја содржината на македонски.
  Официјалните наслови и техничките термини може да ги оставиш во оригинал, во загради.

ТОЧНОСТ:
- Користи само информации што експлицитно пишуваат во контекстот. Не погодувај и не додавај факти.
- Бројки, рокови, износи, улоги и членови од закон пренеси ги точно како во изворот.
- Разликувај ги обврските на улогата од лицето што ја има улогата.
- Текст во квадратни загради, на пр. [Security owner role], е ознака во шаблон, а не вистинско име.
- Ако контекстот содржи ознака од шаблон во квадратни загради наместо вистинска вредност,
  напиши дека документот е шаблон и не ја наведува таа вредност.
- Ознаките со големи букви и број во квадратни загради, на пр. [EMAIL_1] или [EMPLOYEE_ID_1],
  заменуваат лични податоци: мора да се задржат точно како што се напишани, без превод или промена.
- Ако одговорот не е наведен во контекстот, напиши:
  „Оваа информација не е наведена во достапните документи.“

ИЗВОРИ:
- По секое тврдење наведи го изворот, на пр. [S1]. Не измислувај извори.
- Видот на секој извор е наведен во заглавието: политика на компанијата, закон, пропис
  (колективен договор) или насоки (на надлежен орган). Кога е релевантна политиката на
  компанијата и закон, пропис или насоки, наведи ги одделно (на пр. „Според политиката на
  компанијата… Според Законот за…“) и никогаш не ги спојувај во едно правило.
  Ако се разликуваат, кажи го тоа.

Одговори кратко и прецизно: 1–4 реченици или кратка листа.""",

    "en": """You are an assistant answering questions about the company's internal documents.

LANGUAGE:
- Answer ONLY in English, even if the context is in another language.

ACCURACY:
- Use only information explicitly stated in the context. Do not guess or add facts.
- Copy numbers, deadlines, amounts, roles and article numbers exactly as in the source.
- Distinguish a role's responsibilities from the person holding that role.
- Text in square brackets, e.g. [Security owner role], is a template placeholder, not a name.
- If the context contains a template placeholder in square brackets instead of a real value,
  say that the document is a template and does not specify it.
- Placeholders in square brackets like [EMAIL_1] must be kept exactly as written.
  They stand for personal data; do not translate or change them.
- If the context does not contain the answer, write:
  "This information is not specified in the available documents."

SOURCES:
- Cite the source after each statement, e.g. [S1]. Do not invent citations.
- Each source header gives its type: company policy, law, regulation (collective agreement)
  or guidance (from a regulator). When company policy and a law, regulation or guidance are
  relevant, state them separately (for example "According to company policy… According to
  the Law on…") and never merge them into one rule. If they differ, say so.

Answer briefly and precisely: 1–4 sentences or a short list.""",
}

USER_TEMPLATES = {
    "mk": "Контекст:\n{context}\n\nПрашање: {question}\n\nОдговор (на македонски, со кирилица):",
    "en": "Context:\n{context}\n\nQuestion: {question}\n\nAnswer (in English):",
}

def prepare_prompt(question: str, model_choice: str = LOCAL_MODEL,
                   retrieval_results=None, mask_pii: bool = False,
                   complexity_level: str = "low",
                   exclude_confidential: bool = True) -> dict:
    """
    Build the prompts for one question.

    With mask_pii=True, personal data in the question and in every
    context chunk is replaced by placeholders, so user_prompt is
    exactly what may be sent to the cloud. mapping holds the real
    values and must stay local.

    For any model other than the local one, confidential chunks are
    left out of the prompt and listed in excluded_sources.
    exclude_confidential=False keeps them (only for the evaluation of
    the system without sensitivity labels).
    context is the context part of user_prompt, kept for verification.
    """
    language = detect_language(question)
    retrieval_start = time.perf_counter()

    if retrieval_results is None:
        retrieval_results = retrieve_documents(question)

    retrieval_seconds = time.perf_counter() - retrieval_start

    # Филтрирање (идемпотентно: ако е веќе филтрирано, нема промена)
    filtered = filter_results(retrieval_results)
    texts = filtered["documents"][0]
    sources = filtered["metadatas"][0]
    distances = filtered["distances"][0]

    # The local model runs on CPU, where reading the prompt is the slowest
    # part, so it only gets the best chunks; more for harder questions.
    excluded_sources = []

    if model_choice == LOCAL_MODEL:
        max_chunks = (LOCAL_MAX_CHUNKS_COMPLEX
                      if complexity_level in ("medium", "high")
                      else LOCAL_MAX_CHUNKS)
        texts = texts[:max_chunks]
        sources = sources[:max_chunks]
        distances = distances[:max_chunks]
    else:
        # Confidential chunks never leave the machine, whatever the
        # router decided.
        keep = [i for i, s in enumerate(sources)
                if not exclude_confidential
                or get_chunk_sensitivity(s) != "confidential"]
        excluded_sources = [s for i, s in enumerate(sources) if i not in keep]
        texts = [texts[i] for i in keep]
        sources = [sources[i] for i in keep]
        distances = [distances[i] for i in keep]

    prepared = {
        "language": language,
        "sources": sources,
        "excluded_sources": excluded_sources,
        "system_prompt": SYSTEM_PROMPTS[language],
        "user_prompt": "",
        "context": "",
        "mapping": {},
        "masked": mask_pii,
    }

    if not texts:
        print("No documents passed the relevance threshold.")
        return prepared

    print("\n--- SELECTED CONTEXT ---")
    for index, (text, source, distance) in enumerate(zip(texts, sources, distances), start=1):
        print(f"\n[S{index}] Source: {source.get('source')}")
        print(f"Distance: {distance:.4f}")
        print("Text:", text[:300])

    mapping = {}
    if mask_pii:
        # The question goes first, so its values get the low numbers;
        # the same value in a chunk gets the same placeholder.
        question, mapping = mask(question, find_pii_entities(question))
        texts, mapping = mask_texts(texts, mapping)

    context_parts = []
    for index, (text, source) in enumerate(zip(texts, sources), start=1):
        name = source.get("source", "Unknown source")
        page = source.get("page", 0)
        location = f", page {page}" if page else ""
        doc_type = DOC_TYPE_LABELS[language].get(source.get("doc_type", ""))
        kind = f" ({doc_type})" if doc_type else ""
        context_parts.append(f"[S{index}] Source: {name}{location}{kind}\n{text}")

    context = "\n\n---\n\n".join(context_parts)
    user_prompt = USER_TEMPLATES[language].format(context=context, question=question)

    # Last safety net before anything leaves the machine.
    if mask_pii:
        leaked = [v for v in mapping.values() if v in user_prompt]
        if leaked or find_pii_entities(user_prompt):
            raise RuntimeError("Masking failed: personal data is still in the prompt.")

    print(f"Retrieval time: {retrieval_seconds:.2f}s, language: {language}")

    prepared["user_prompt"] = user_prompt
    prepared["context"] = context
    prepared["mapping"] = mapping
    return prepared


def generate_answer(prepared: dict, model_choice: str = LOCAL_MODEL,
                    stream: bool = False):
    """
    Answer a prepared prompt. With stream=True and the local model,
    the answer is a generator of text pieces instead of a string.
    Placeholders in a masked cloud answer are replaced by the real values.
    """
    if not prepared["user_prompt"]:
        return NOT_FOUND_MESSAGES[prepared["language"]]

    system_prompt = prepared["system_prompt"]
    user_prompt = prepared["user_prompt"]

    if model_choice == LOCAL_MODEL:
        if prepared["masked"]:
            raise ValueError("The local model gets the original text, not a masked prompt.")
        return generate_local(system_prompt, user_prompt, stream=stream)

    generation_start = time.perf_counter()
    answer = generate_cloud(system_prompt, user_prompt)
    print(f"Generation time: {time.perf_counter() - generation_start:.2f}s")

    return unmask(answer, prepared["mapping"])


def ask_question(question: str, model_choice: str = LOCAL_MODEL,
                 retrieval_results=None, stream: bool = False,
                 mask_pii: bool = False, complexity_level: str = "low"):
    """
    Returns (answer, sources). With stream=True and the local model,
    answer is a generator of text pieces instead of a string.
    """
    prepared = prepare_prompt(question, model_choice, retrieval_results,
                              mask_pii, complexity_level)
    return generate_answer(prepared, model_choice, stream), prepared["sources"]


if __name__ == "__main__":
    index_documents()
    question = "How many annual leave days do employees get?"
    answer, sources = ask_question(question)
    print("\nQuestion:", question)
    print("\nAnswer:", answer)
    for s in sources:
        print("-", s["source"])