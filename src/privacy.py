import re
from datetime import date

from src import config


# --------------------------------------------------
# PATTERNS
# --------------------------------------------------
# Each pattern finds candidates; some types are then checked by a
# validator (date + checksum for ЕМБГ, number plan for phones), so
# look-alike numbers such as amounts, years and dates are not flagged.

EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

EMPLOYEE_ID_PATTERN = re.compile(
    r"\bEMP-[A-Z0-9]+(?:-[A-Z0-9]+)*\b", re.IGNORECASE
)

# ЕМБГ / JMBG: exactly 13 digits, not part of a longer number.
EMBG_PATTERN = re.compile(r"(?<!\d)\d{13}(?!\d)")

# MK IBAN: MK + 2 check digits + 15 characters, optionally in groups of 4.
IBAN_PATTERN = re.compile(r"(?<![A-Z0-9])MK\d{2}(?: ?[0-9A-Z]){15}(?![0-9A-Z])")

# Macedonian phones: +389 / 00389 / 0, then the national number in
# groups of digits separated by a space, dash or slash.
_PHONE_SEPARATOR = r"[\s\-/]?"
PHONE_PATTERN = re.compile(
    r"(?<![\w.,+/-])"
    r"(?:(?:\+|00)389" + _PHONE_SEPARATOR + r"(?:\(0\)" + _PHONE_SEPARATOR + r")?"
    r"|\(?0)"
    r"\d{1,2}\)?"
    r"(?:" + _PHONE_SEPARATOR + r"\d{2,4}){1,4}"
    r"(?![\w.,/-]?\d)"
)

# Macedonian national numbers have 8 digits:
# 2xxxxxxx (Skopje), 3[1-4]xxxxxx / 4[2-8]xxxxxx (regions), 7xxxxxxx (mobile).
NATIONAL_NUMBER_PATTERN = re.compile(r"(?:2\d|3[1-4]|4[2-8]|7\d)\d{6}")

# When matches overlap, the more specific type wins.
TYPE_PRIORITY = ["iban", "embg", "email", "employee_id", "phone"]


# --------------------------------------------------
# VALIDATORS
# --------------------------------------------------

def is_valid_embg(value: str) -> bool:
    """
    ЕМБГ format: DD MM YYY RR BBB K.
    The first 7 digits must be a real past date and K must match
    the JMBG checksum (mod 11 over weights 7..2).
    """
    if not re.fullmatch(r"\d{13}", value):
        return False

    digits = [int(c) for c in value]
    day = int(value[0:2])
    month = int(value[2:4])
    year_part = int(value[4:7])
    # 9xx = 1900s, 0xx = 2000s (8xx = 1800s for very old records)
    year = 1000 + year_part if year_part >= 800 else 2000 + year_part

    try:
        birth_date = date(year, month, day)
    except ValueError:
        return False

    if birth_date > date.today():
        return False

    weighted = sum((7 - i) * (digits[i] + digits[i + 6]) for i in range(6))
    control = 11 - weighted % 11
    if control > 9:
        control = 0

    return control == digits[12]


def phone_national_number(value: str) -> str | None:
    """Return the 8-digit national number, or None if it is not a valid MK phone."""
    digits = re.sub(r"\D", "", value)

    if digits.startswith("00389"):
        national = digits[5:]
    elif digits.startswith("389") and value.lstrip("(").startswith("+"):
        national = digits[3:]
    elif digits.startswith("0"):
        national = digits[1:]
    else:
        return None

    # "+389 (0)70 ..." writes the trunk 0 as well
    if national.startswith("0") and "(0)" in value:
        national = national[1:]

    if NATIONAL_NUMBER_PATTERN.fullmatch(national):
        return national
    return None


def is_role_mailbox(email: str) -> bool:
    """
    True for a functional mailbox such as incident-response@gitlab.com
    or LeaveSupport@ourtilt.com, which is not personal data.

    The local part is split on . _ - + and on camelCase, and every word
    must be in config.ROLE_MAILBOX_WORDS. A local part that looks like a
    personal name ("marko", "ana.petreska", "rallen") has a word that is
    not in the list, so it stays personal data.
    """
    local = email.split("@", 1)[0]
    local = re.sub(r"(?<=[a-z])(?=[A-Z])", "-", local)
    words = [w for w in re.split(r"[._+-]+", local.lower()) if w]
    return bool(words) and all(w in config.ROLE_MAILBOX_WORDS for w in words)


# --------------------------------------------------
# DETECTION
# --------------------------------------------------

def _find(pattern: re.Pattern, entity_type: str, text: str, validator=None) -> list[dict]:
    entities = []
    for match in pattern.finditer(text):
        value = match.group(0)
        if validator is not None and not validator(value):
            continue
        entities.append({
            "type": entity_type,
            "value": value,
            "start": match.start(),
            "end": match.end(),
        })
    return entities


def _remove_overlaps(entities: list[dict]) -> list[dict]:
    """Keep the higher-priority entity when two matches overlap."""
    ranked = sorted(entities, key=lambda e: (TYPE_PRIORITY.index(e["type"]), e["start"]))
    kept = []
    for entity in ranked:
        if all(entity["end"] <= k["start"] or entity["start"] >= k["end"] for k in kept):
            kept.append(entity)
    return sorted(kept, key=lambda e: e["start"])


def find_pii_entities(text: str) -> list[dict]:
    """
    Return detected entities sorted by position:
    [{"type": ..., "value": ..., "start": ..., "end": ...}, ...]
    where text[start:end] == value.
    """
    entities = (
        _find(IBAN_PATTERN, "iban", text)
        + _find(EMBG_PATTERN, "embg", text, is_valid_embg)
        + _find(EMAIL_PATTERN, "email", text, lambda v: not is_role_mailbox(v))
        + _find(EMPLOYEE_ID_PATTERN, "employee_id", text)
        + _find(PHONE_PATTERN, "phone", text, lambda v: phone_national_number(v) is not None)
    )
    return _remove_overlaps(entities)


def detect_pii(text: str) -> dict:
    """
    Detect common personally identifiable information (PII).
    Returns detected categories, the entities with their positions,
    and a simple privacy risk level.
    """
    entities = find_pii_entities(text)

    detected = {}
    for entity in entities:
        detected.setdefault(entity["type"], []).append(entity["value"])

    if detected:
        risk_level = "high"
    else:
        risk_level = "low"

    return {
        "contains_pii": bool(detected),
        "risk_level": risk_level,
        "detected": detected,
        "entities": entities,
    }


if __name__ == "__main__":
    test_questions = [
        "What is the IT security policy?",
        "What is the policy for ana.petreska@pharmatech.mk?",
        "Report incidents to incident-response@gitlab.com.",
        "Contact the employee at +389 70 123 456.",
        "Check employee EMP-12345.",
        "Explain the access request process for employee ID EMP-TEST-1042.",
        "Мојот ЕМБГ е 0101990450006, сметка MK07 2501 2000 0058 984.",
        "Според Член 5, надоместокот е 500 EUR од 01.03.2024.",
    ]

    for question in test_questions:
        result = detect_pii(question)

        print("\nQuestion:", question)
        print("Privacy result:", result)
