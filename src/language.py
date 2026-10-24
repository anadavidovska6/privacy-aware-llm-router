
import re

CYRILLIC = re.compile(r"[Ѐ-ӿ]")
LATIN = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> str:
    """
    Return "mk" when the text is written mostly in Cyrillic,
    otherwise "en".
    """
    cyrillic_count = len(CYRILLIC.findall(text))
    latin_count = len(LATIN.findall(text))

    return "mk" if cyrillic_count > latin_count else "en"


if __name__ == "__main__":
    for text in [
        "Кој ја одржува безбедносната политика?",
        "Спореди ги одговорностите на Executive sponsor и Security owner.",
        "Who maintains the security policy?",
    ]:
        print(detect_language(text), "-", text)
