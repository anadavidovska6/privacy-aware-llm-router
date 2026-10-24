
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from .env")

# Maximum duration of one request: 25 seconds.
client = genai.Client(
    api_key=API_KEY,
    http_options=types.HttpOptions(timeout=25000)
)

# Tried in order. If a model is overloaded (503), times out (504)
# or is out of quota (429), the next Gemini model is used instead
# of falling back to the local model.
MODEL_NAMES = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
]

# Errors after which another Gemini model is worth trying.
RETRYABLE_CODES = {404, 429, 500, 502, 503, 504}

# A model that just failed is skipped for this many seconds,
# so later questions do not wait for the same timeout again.
COOLDOWN_SECONDS = 300

_failed_at: dict[str, float] = {}

GENERATION_CONFIG = dict(
    temperature=0.2,
    automatic_function_calling=types.AutomaticFunctionCallingConfig(
        disable=True
    ),
)


def _models_to_try() -> list[str]:
    now = time.time()
    healthy = [
        model for model in MODEL_NAMES
        if now - _failed_at.get(model, 0) > COOLDOWN_SECONDS
    ]
    # If every model failed recently, try them all again anyway.
    return healthy or MODEL_NAMES


def generate_cloud(system_prompt: str, user_prompt: str) -> str:
    failures = []

    for model in _models_to_try():
        try:
            response = client.models.generate_content(
                model=model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    **GENERATION_CONFIG
                )
            )

        except errors.APIError as error:
            code = getattr(error, "code", None)

            # Wrong API key, bad request, etc. – another model won't help.
            if code not in RETRYABLE_CODES:
                raise

            failures.append(f"{model}: {code}")

        except Exception as error:
            # Network errors and client-side timeouts.
            failures.append(f"{model}: {type(error).__name__}")

        else:
            if response.text:
                _failed_at.pop(model, None)
                print(f"[gemini] answered by {model}", flush=True)
                return response.text

            failures.append(f"{model}: empty response")

        _failed_at[model] = time.time()
        print(f"[gemini] {failures[-1]}, trying next model", flush=True)

    raise RuntimeError(
        "All Gemini models failed (" + "; ".join(failures) + ")"
    )


if __name__ == "__main__":
    answer = generate_cloud(
        "Одговарај на македонски јазик, со кирилица.",
        "Објасни што е интерна база на знаење."
    )

    print(answer)
