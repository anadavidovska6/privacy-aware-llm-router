"""
Automatic checks of an answer against the question and the context
that was actually given to the model. They catch mistakes the local
model makes: wrong or broken language, missing or invented citations,
a false "not specified", numbers that are not in the sources, and
template placeholders repeated as real values.
"""

import re
from dataclasses import dataclass, field

from src.language import detect_language
from src.masking import unmask

# --------------------------------------------------
# PATTERNS
# --------------------------------------------------

# [S1], [S1, S2], [S1,2]
CITATION = re.compile(r"\[S(\d+(?:\s*,\s*S?\d+)*)\]")
# The header of each context chunk: "[S1] Source: hr_policy.txt"
CONTEXT_SOURCE = re.compile(r"^\[S(\d+)\] Source:", re.MULTILINE)

# A masking placeholder such as [EMAIL_1], with the brackets.
MASKING_PLACEHOLDER = re.compile(r"\[[A-Z]+(?:_[A-Z]+)*_\d+\]")

# Bracketed text with at least one letter, not a Markdown link "[text](url)".
BRACKETED = re.compile(r"\[([^\[\]\n]*[^\W\d_][^\[\]\n]*)\](?!\()")

PARENTHESIZED = re.compile(r"\([^()]*\)")
URL = re.compile(r"\b(?:https?://|www\.)\S+")
EMAIL = re.compile(r"\b\S+@\S+\.\w+\b")
# File names and identifiers such as hr_policy.txt or ISO/IEC.
TECHNICAL_TOKEN = re.compile(r"\b\S*[A-Za-z]\S*[._/]\S*[A-Za-z0-9]\b")

LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")
CYRILLIC_LETTER = re.compile(r"[Ѐ-ӿ]")
MIXED_SCRIPT_WORD = re.compile(
    r"\b(?=\w*[Ѐ-ӿ])(?=\w*[A-Za-z])\w+\b"
)
MACEDONIAN_LETTERS = set("абвгдѓежзѕијклљмнњопрстќуфхцчџш")

# Numbered list markers at the start of a line: "1. " or "2) "
LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)
NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*")
THOUSANDS = re.compile(r"\d{1,3}(?:[.,]\d{3})+")

NOT_FOUND_PHRASES = re.compile(
    r"не\s+е\s+наведен|не\s+се\s+наведени|не\s+е\s+спомен|не\s+се\s+спомен"
    r"|нема\s+(?:информаци|податоци)|не\s+содржи"
    r"|not\s+(?:specified|mentioned|stated|provided|included)"
    r"|does\s+not\s+(?:specify|mention|state|contain|provide)"
    r"|no\s+information",
    re.IGNORECASE,
)
# An answer that explains the document is a template is a correct
# "not specified", as the system prompts ask for.
TEMPLATE_WORDS = re.compile(r"шаблон|template", re.IGNORECASE)


@dataclass
class VerificationResult:
    passed: bool
    failures: list[str] = field(default_factory=list)


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def _cited_numbers(text: str) -> list[int]:
    numbers = []
    for match in CITATION.finditer(text):
        numbers += [int(n) for n in re.findall(r"\d+", match.group(1))]
    return numbers


def _without_markup(text: str) -> str:
    """Remove citations and masking placeholders, which are not content."""
    text = CITATION.sub(" ", text)
    return MASKING_PLACEHOLDER.sub(" ", text)


def _normalize_number(token: str) -> str:
    """1,500 and 1.500 are the same amount; 2,5 and 2.5 the same decimal."""
    if THOUSANDS.fullmatch(token):
        token = re.sub(r"[.,]", "", token)
    else:
        token = token.replace(",", ".")
    return token.lstrip("0") or "0"


def _numbers(text: str) -> set[str]:
    return {_normalize_number(n) for n in NUMBER.findall(text)}


def _template_placeholders(text: str) -> list[str]:
    """Bracketed text that is neither a citation nor a masking placeholder."""
    text = _without_markup(text)
    return [f"[{m.group(1)}]" for m in BRACKETED.finditer(text)
            if m.group(1).strip().lower() not in ("x", "")]


# --------------------------------------------------
# CHECKS
# --------------------------------------------------

def check_language(answer: str, question: str) -> list[str]:
    """
    The answer must be in the question's language. English official
    terms in parentheses are allowed, as are acronyms (IT, GDPR),
    file names, URLs and e-mail addresses.
    """
    language = detect_language(question)
    text = _without_markup(answer)
    text = BRACKETED.sub(" ", text)
    text = PARENTHESIZED.sub(" ", text)
    text = URL.sub(" ", text)
    text = EMAIL.sub(" ", text)
    text = TECHNICAL_TOKEN.sub(" ", text)

    failures = []

    if language == "mk":
        if detect_language(text) != "mk":
            failures.append("language: the answer is not in Macedonian")

        mixed = MIXED_SCRIPT_WORD.findall(text)
        if mixed:
            failures.append(
                "language: words mixing Cyrillic and Latin letters: " + ", ".join(mixed)
            )

        text = MIXED_SCRIPT_WORD.sub(" ", text)
        english = [w for w in LATIN_WORD.findall(text) if not w.isupper()]
        if english:
            failures.append(
                "language: English words outside parentheses: "
                + ", ".join(dict.fromkeys(english))
            )

        foreign = sorted({c for c in text.lower()
                          if CYRILLIC_LETTER.match(c) and c not in MACEDONIAN_LETTERS})
        if foreign:
            failures.append(
                "language: letters that are not Macedonian: " + ", ".join(foreign)
            )
    else:
        if detect_language(text) != "en" or CYRILLIC_LETTER.search(text):
            failures.append("language: Cyrillic text outside parentheses in an English answer")

    return failures


def is_not_found_answer(answer: str) -> bool:
    """
    The answer as a whole says the information is not specified: it has
    no citation and does not explain that the document is a template.
    A partial answer that cites sources and says one detail is missing
    does not count.
    """
    return (bool(NOT_FOUND_PHRASES.search(answer))
            and not _cited_numbers(answer)
            and not TEMPLATE_WORDS.search(answer))


def check_not_found(answer: str, chunk_count: int) -> list[str]:
    """A "not specified" answer although relevant chunks were given."""
    if chunk_count and is_not_found_answer(answer):
        return [
            "false not found: the answer says the information is not specified "
            f"although {chunk_count} relevant chunk(s) were given"
        ]
    return []


def check_citations(answer: str, context: str) -> list[str]:
    available = {int(n) for n in CONTEXT_SOURCE.findall(context)}
    cited = _cited_numbers(answer)

    if not cited:
        return ["citations: no [S#] citation"]

    invented = sorted(set(cited) - available)
    if invented:
        return [
            "citations: cited sources not in the context: "
            + ", ".join(f"S{n}" for n in invented)
        ]
    return []


def check_numbers(answer: str, question: str, context: str) -> list[str]:
    """Every number in the answer must appear in the context (or the question)."""
    text = LIST_MARKER.sub(" ", _without_markup(answer))
    allowed = _numbers(context) | _numbers(question)

    missing = [n for n in NUMBER.findall(text)
               if _normalize_number(n) not in allowed]
    if missing:
        return ["numbers not in the context: " + ", ".join(dict.fromkeys(missing))]
    return []


def check_template_placeholders(answer: str) -> list[str]:
    """
    A template placeholder like [Security reporting channel] in the
    answer is repeated as if it were a real value, unless the answer
    says the document is a template.
    """
    placeholders = _template_placeholders(answer)
    if placeholders and not TEMPLATE_WORDS.search(answer):
        return [
            "template placeholder repeated as a value: "
            + ", ".join(dict.fromkeys(placeholders))
        ]
    return []


# --------------------------------------------------
# PUBLIC API
# --------------------------------------------------

def verify_answer(answer: str, question: str, context: str) -> VerificationResult:
    """
    Check an answer against the question and the context string given
    to the model (chunks headed "[S1] Source: ..."). Returns whether
    every check passed and the reason for each failed check.
    """
    chunk_count = len(set(CONTEXT_SOURCE.findall(context)))

    failures = check_language(answer, question)

    # A "not specified" answer has nothing to cite, so it is checked
    # only for being a false "not found".
    if is_not_found_answer(answer):
        failures += check_not_found(answer, chunk_count)
    else:
        failures += check_citations(answer, context)

    failures += check_numbers(answer, question, context)
    failures += check_template_placeholders(answer)

    return VerificationResult(passed=not failures, failures=failures)


def verify_prepared(answer: str, question: str, prepared: dict) -> VerificationResult:
    """
    Verify an answer against a prompt from rag.prepare_prompt. A masked
    cloud answer comes back with the real values restored, so the
    context is unmasked the same way before comparing.
    """
    context = unmask(prepared.get("context", ""), prepared.get("mapping", {}))
    return verify_answer(answer, question, context)
