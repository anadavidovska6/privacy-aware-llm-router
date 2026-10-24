import ollama

EMBEDDING_MODEL = "bge-m3"
KEEP_ALIVE = "60m"


def create_embedding(text: str) -> list[float]:
    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=text,
        options={"num_ctx": 1024},
        keep_alive=KEEP_ALIVE,
    )
    return response["embeddings"][0]


def create_embeddings(texts: list[str]) -> list[list[float]]:
    """Batch embedding: one call for many chunks."""
    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=texts,
        options={"num_ctx": 1024},
        keep_alive=KEEP_ALIVE,
    )
    return response["embeddings"]


def warmup_embeddings() -> None:
    """Load the embedding model into memory ahead of the first question."""
    create_embedding("warmup")


if __name__ == "__main__":
    vector = create_embedding("Колку денови годишен одмор имаат вработените?")
    print("Vector length:", len(vector))
