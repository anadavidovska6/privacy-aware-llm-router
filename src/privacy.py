
import re


# Patterns for detecting common personal information
PII_PATTERNS = {
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",

    "phone": r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)\d{3}[\s.-]?\d{3,4}(?!\w)",

    "employee_id": r"\bEMP-[A-Z0-9]+(?:-[A-Z0-9]+)*\b"
}


def detect_pii(text: str) -> dict:
    """
    Detect common personally identifiable information (PII).
    Returns detected categories and a simple privacy risk level.
    """
    detected = {}

    for category, pattern in PII_PATTERNS.items():
        matches = re.findall(pattern, text, flags=re.IGNORECASE)

        if matches:
            detected[category] = matches

    if detected:
        risk_level = "high"
    else:
        risk_level = "low"

    return {
        "contains_pii": bool(detected),
        "risk_level": risk_level,
        "detected": detected
    }


if __name__ == "__main__":
    test_questions = [
        "What is the IT security policy?",
        "What is the policy for ana.petreska@pharmatech.mk?",
        "Contact the employee at +389 70 123 456.",
        "Check employee EMP-12345.",
        "Explain the access request process for employee ID EMP-TEST-1042."
    ]

    for question in test_questions:
        result = detect_pii(question)

        print("\nQuestion:", question)
        print("Privacy result:", result)
