import json
import re
import time
from pathlib import Path

import chromadb
import pymupdf
from docx import Document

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
    BATCH_SIZE,
    RELEVANCE_THRESHOLD,
    RELATIVE_MARGIN,
    DEFAULT_SENSITIVITY,
)

DOCUMENTS_DIR = Path("data/documents")
LABELS_FILE = Path("data/document_labels.json")
VECTORSTORE_DIR = "vectorstore"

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

def clean_pdf_text(text: str) -> str:
    """PDF често има еден збор по ред; споиме преломи во празно место."""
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

    if suffix == ".txt":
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

def _split_units(text: str, size: int) -> list[str]:
    units = []
    for section in re.split(r"(?=Член\s+\d+)", text):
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


def load_documents():
    documents = []
    supported = {".txt", ".pdf", ".docx"}
    labels = load_document_labels()

    for file_path in sorted(DOCUMENTS_DIR.iterdir()):
        if not file_path.is_file() or file_path.suffix.lower() not in supported:
            continue

        document_sensitivity = get_document_sensitivity(file_path.name, labels)

        chunk_index = 0
        for page_info in extract_text(file_path):
            for chunk in chunk_text(page_info["text"]):
                if is_low_quality_chunk(chunk):
                    continue
                documents.append({
                    "id": f"{file_path.stem}_{page_info['page'] or 'all'}_{chunk_index}",
                    "text": chunk,
                    "source": file_path.name,
                    "page": page_info["page"],
                    "sensitivity": chunk_sensitivity(chunk, document_sensitivity),
                })
                chunk_index += 1

    return documents


# --------------------------------------------------
# INDEXING (batch + напредок)
# --------------------------------------------------

def index_documents():
    global collection

    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, metadata=COLLECTION_META
    )

    documents = load_documents()
    total = len(documents)
    print(f"Total chunks to embed: {total}", flush=True)

    start = time.perf_counter()

    for i in range(0, total, BATCH_SIZE):
        batch = documents[i:i + BATCH_SIZE]
        embeddings = create_embeddings([d["text"] for d in batch])

        collection.upsert(
            ids=[d["id"] for d in batch],
            documents=[d["text"] for d in batch],
            embeddings=embeddings,
            metadatas=[
                {"source": d["source"], "page": d["page"] or 0,
                 "sensitivity": d["sensitivity"]}
                for d in batch
            ],
        )

        done = min(i + BATCH_SIZE, total)
        elapsed = time.perf_counter() - start
        print(f"Indexed {done}/{total} ({elapsed:.0f}s)", flush=True)

    print(f"Indexed {total} document chunks.")


# --------------------------------------------------
# RETRIEVAL
# --------------------------------------------------

def retrieve_documents(question: str, n_results: int = TOP_K):
    count = collection.count()
    if count == 0:
        return {"documents": [[]], "metadatas": [[]], "distances": [[]], "ids": [[]]}

    query_embedding = create_embedding(question)

    return collection.query(
        query_embeddings=[query_embedding],
        n_results=min(n_results, count),
        include=["documents", "metadatas", "distances"],
    )


def filter_results(results: dict, threshold: float = RELEVANCE_THRESHOLD,
                   margin: float = RELATIVE_MARGIN) -> dict:
    """Праг + релативна маргина во однос на најдоброто парче."""
    docs = (results.get("documents") or [[]])[0] or []
    metas = (results.get("metadatas") or [[]])[0] or []
    dists = (results.get("distances") or [[]])[0] or []
    ids = (results.get("ids") or [[]])[0] or []

    best = min(dists) if dists else None
    keep = [
        i for i, d in enumerate(dists)
        if d <= threshold and d <= best + margin
    ]

    return {
        "documents": [[docs[i] for i in keep]],
        "metadatas": [[metas[i] for i in keep]],
        "distances": [[dists[i] for i in keep]],
        "ids": [[ids[i] for i in keep]] if ids else [[]],
    }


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
- Ознаките со големи букви и број во квадратни загради, на пр. [EMAIL_1] или [EMPLOYEE_ID_1],
  заменуваат лични податоци: мора да се задржат точно како што се напишани, без превод или промена.
- Ако одговорот не е наведен во контекстот, напиши:
  „Оваа информација не е наведена во достапните документи.“

ИЗВОРИ:
- По секое тврдење наведи го изворот, на пр. [S1]. Не измислувај извори.

Одговори кратко и прецизно: 1–4 реченици или кратка листа.""",

    "en": """You are an assistant answering questions about the company's internal documents.

LANGUAGE:
- Answer ONLY in English, even if the context is in another language.

ACCURACY:
- Use only information explicitly stated in the context. Do not guess or add facts.
- Copy numbers, deadlines, amounts, roles and article numbers exactly as in the source.
- Distinguish a role's responsibilities from the person holding that role.
- Text in square brackets, e.g. [Security owner role], is a template placeholder, not a name.
- Placeholders in square brackets like [EMAIL_1] must be kept exactly as written.
  They stand for personal data; do not translate or change them.
- If the context does not contain the answer, write:
  "This information is not specified in the available documents."

SOURCES:
- Cite the source after each statement, e.g. [S1]. Do not invent citations.

Answer briefly and precisely: 1–4 sentences or a short list.""",
}

USER_TEMPLATES = {
    "mk": "Контекст:\n{context}\n\nПрашање: {question}\n\nОдговор (на македонски, со кирилица):",
    "en": "Context:\n{context}\n\nQuestion: {question}\n\nAnswer (in English):",
}

def prepare_prompt(question: str, model_choice: str = LOCAL_MODEL,
                   retrieval_results=None, mask_pii: bool = False) -> dict:
    """
    Build the prompts for one question.

    With mask_pii=True, personal data in the question and in every
    context chunk is replaced by placeholders, so user_prompt is
    exactly what may be sent to the cloud. mapping holds the real
    values and must stay local.

    For any model other than the local one, confidential chunks are
    left out of the prompt and listed in excluded_sources.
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
    # part, so it only gets the best chunks.
    excluded_sources = []

    if model_choice == LOCAL_MODEL:
        texts = texts[:LOCAL_MAX_CHUNKS]
        sources = sources[:LOCAL_MAX_CHUNKS]
        distances = distances[:LOCAL_MAX_CHUNKS]
    else:
        # Confidential chunks never leave the machine, whatever the
        # router decided.
        keep = [i for i, s in enumerate(sources)
                if get_chunk_sensitivity(s) != "confidential"]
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
        context_parts.append(f"[S{index}] Source: {name}{location}\n{text}")

    context = "\n\n---\n\n".join(context_parts)
    user_prompt = USER_TEMPLATES[language].format(context=context, question=question)

    # Last safety net before anything leaves the machine.
    if mask_pii:
        leaked = [v for v in mapping.values() if v in user_prompt]
        if leaked or find_pii_entities(user_prompt):
            raise RuntimeError("Masking failed: personal data is still in the prompt.")

    print(f"Retrieval time: {retrieval_seconds:.2f}s, language: {language}")

    prepared["user_prompt"] = user_prompt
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
                 mask_pii: bool = False):
    """
    Returns (answer, sources). With stream=True and the local model,
    answer is a generator of text pieces instead of a string.
    """
    prepared = prepare_prompt(question, model_choice, retrieval_results, mask_pii)
    return generate_answer(prepared, model_choice, stream), prepared["sources"]


if __name__ == "__main__":
    index_documents()
    question = "How many annual leave days do employees get?"
    answer, sources = ask_question(question)
    print("\nQuestion:", question)
    print("\nAnswer:", answer)
    for s in sources:
        print("-", s["source"])