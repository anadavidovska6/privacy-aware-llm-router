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

DOCUMENTS_DIR = Path("data/documents")
VECTORSTORE_DIR = "vectorstore"

# ---- Config (сè на едно место) ----
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 3
LOCAL_MAX_CHUNKS = 2   # помалку контекст = побрз локален одговор
BATCH_SIZE = 16
# Cosine distance (0 = идентично). ПРЕКАЛИБРИРАЈ по првиот тест со bge-m3:
# постави го помеѓу дистанците на релевантни и нерелевантни прашања.
RELEVANCE_THRESHOLD = 0.55
RELATIVE_MARGIN = 0.12   # задржи само парчиња блиски до најдоброто

COLLECTION_NAME = "enterprise_knowledge"
COLLECTION_META = {"hnsw:space": "cosine"}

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


def load_documents():
    documents = []
    supported = {".txt", ".pdf", ".docx"}

    for file_path in sorted(DOCUMENTS_DIR.iterdir()):
        if not file_path.is_file() or file_path.suffix.lower() not in supported:
            continue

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
                {"source": d["source"], "page": d["page"] or 0}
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

NOT_FOUND_MESSAGES = {
    "mk": "Не се пронајдени доволно релевантни информации во интерните документи.",
    "en": "No sufficiently relevant information was found in the internal documents.",
}


def ask_question(question: str, model_choice: str = "Local (Ollama)",
                 retrieval_results=None, stream: bool = False):
    """
    Returns (answer, sources). With stream=True and the local model,
    answer is a generator of text pieces instead of a string.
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
    if model_choice == "Local (Ollama)":
        texts = texts[:LOCAL_MAX_CHUNKS]
        sources = sources[:LOCAL_MAX_CHUNKS]
        distances = distances[:LOCAL_MAX_CHUNKS]

    if not texts:
        print("No documents passed the relevance threshold.")
        return NOT_FOUND_MESSAGES[language], []

    context_parts = []
    for index, (text, source) in enumerate(zip(texts, sources), start=1):
        name = source.get("source", "Unknown source")
        page = source.get("page", 0)
        location = f", page {page}" if page else ""
        context_parts.append(f"[S{index}] Source: {name}{location}\n{text}")

    context = "\n\n---\n\n".join(context_parts)

    print("\n--- SELECTED CONTEXT ---")
    for index, (text, source, distance) in enumerate(zip(texts, sources, distances), start=1):
        print(f"\n[S{index}] Source: {source.get('source')}")
        print(f"Distance: {distance:.4f}")
        print("Text:", text[:300])

    system_prompt = SYSTEM_PROMPTS[language]
    user_prompt = USER_TEMPLATES[language].format(context=context, question=question)

    print(f"Retrieval time: {retrieval_seconds:.2f}s, language: {language}")

    if model_choice == "Local (Ollama)":
        return generate_local(system_prompt, user_prompt, stream=stream), sources

    generation_start = time.perf_counter()
    answer = generate_cloud(system_prompt, user_prompt)
    print(f"Generation time: {time.perf_counter() - generation_start:.2f}s")

    return answer, sources


if __name__ == "__main__":
    index_documents()
    question = "How many annual leave days do employees get?"
    answer, sources = ask_question(question)
    print("\nQuestion:", question)
    print("\nAnswer:", answer)
    for s in sources:
        print("-", s["source"])