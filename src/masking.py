import re

from src.privacy import find_pii_entities


# Matches placeholders such as [EMAIL_1] or [EMPLOYEE_ID_12].
# Brackets are optional when unmasking, because a model sometimes drops them.
PLACEHOLDER_PATTERN = re.compile(r"\[?\b([A-Z]+(?:_[A-Z]+)*_\d+)\b\]?")


def _placeholder(entity_type: str, number: int) -> str:
    return f"[{entity_type.upper()}_{number}]"


def mask(text: str, entities: list[dict], mapping: dict | None = None) -> tuple[str, dict]:
    """
    Replace each entity value with a placeholder like [EMAIL_1].

    mapping is {placeholder: real value}. Pass the mapping returned for
    one text into the next call, so the same value gets the same
    placeholder in the question and in every context chunk.
    Returns (masked_text, mapping); the given mapping is not modified.
    """
    mapping = dict(mapping or {})
    by_value = {value: placeholder for placeholder, value in mapping.items()}
    entities = sorted(entities, key=lambda e: e["start"])

    # Number new values in reading order: the first email is [EMAIL_1].
    for entity in entities:
        value = entity["value"]
        if value not in by_value:
            prefix = f"[{entity['type'].upper()}_"
            number = 1 + sum(1 for p in mapping if p.startswith(prefix))
            placeholder = _placeholder(entity["type"], number)
            mapping[placeholder] = value
            by_value[value] = placeholder

    masked = text
    # Replace from the end, so earlier positions stay valid.
    for entity in reversed(entities):
        placeholder = by_value[entity["value"]]
        masked = masked[:entity["start"]] + placeholder + masked[entity["end"]:]

    return masked, mapping


def mask_texts(texts: list[str], mapping: dict | None = None) -> tuple[list[str], dict]:
    """Detect and mask PII in several texts with one shared mapping."""
    mapping = dict(mapping or {})
    masked_texts = []
    for text in texts:
        masked, mapping = mask(text, find_pii_entities(text), mapping)
        masked_texts.append(masked)
    return masked_texts, mapping


def unmask(answer: str, mapping: dict) -> str:
    """Put the real values back in place of the placeholders."""
    def restore(match: re.Match) -> str:
        placeholder = f"[{match.group(1)}]"
        return mapping.get(placeholder, match.group(0))

    return PLACEHOLDER_PATTERN.sub(restore, answer)
