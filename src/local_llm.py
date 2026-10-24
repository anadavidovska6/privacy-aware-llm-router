import ollama

MODEL_NAME = "gemma3:4b"

# Keep the model in memory between questions so it is not reloaded
# from disk every time (cold start costs ~25 s on CPU).
KEEP_ALIVE = "60m"

OPTIONS = {
    "num_predict": 350,   # 160 сечеше македонски одговори
    "temperature": 0.1,
    "num_ctx": 4096,      # до 3 парчиња x 800 знаци + prompt
}


def _log_stats(response) -> None:
    print(
        f"[ollama] prompt_tokens={response.get('prompt_eval_count')} "
        f"output_tokens={response.get('eval_count')} "
        f"total={(response.get('total_duration') or 0) / 1e9:.1f}s",
        flush=True,
    )


def _stream(messages: list[dict]):
    for chunk in ollama.chat(
        model=MODEL_NAME,
        messages=messages,
        options=OPTIONS,
        keep_alive=KEEP_ALIVE,
        stream=True,
    ):
        if chunk.get("done"):
            _log_stats(chunk)
        yield chunk["message"]["content"]


def generate_local(system_prompt: str, user_prompt: str, stream: bool = False):
    """
    Generate an answer with the local model.
    With stream=True a generator of text pieces is returned,
    so the UI can show the answer while it is being written.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    if stream:
        return _stream(messages)

    response = ollama.chat(
        model=MODEL_NAME,
        messages=messages,
        options=OPTIONS,
        keep_alive=KEEP_ALIVE,
    )
    _log_stats(response)
    return response["message"]["content"]


def warmup_local() -> None:
    """Load the model into memory without generating anything."""
    ollama.chat(model=MODEL_NAME, messages=[], keep_alive=KEEP_ALIVE)


if __name__ == "__main__":
    print(generate_local(
        "Одговарај на македонски јазик, со кирилица.",
        "Објасни што е интерна база на знаење."
    ))
