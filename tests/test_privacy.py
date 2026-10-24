import pytest

from src.privacy import detect_pii, find_pii_entities, is_valid_embg


def types_in(text: str) -> list[str]:
    return [e["type"] for e in find_pii_entities(text)]


# --------------------------------------------------
# ЕМБГ
# --------------------------------------------------

# Checksum-valid ЕМБГ numbers (fictional people).
VALID_EMBG = ["0101990450006", "1503850451236", "2902000412342", "3112999456786"]


@pytest.mark.parametrize("embg", VALID_EMBG)
def test_valid_embg_is_detected(embg):
    result = detect_pii(f"Мојот ЕМБГ е {embg}.")
    assert result["detected"] == {"embg": [embg]}
    assert result["risk_level"] == "high"


@pytest.mark.parametrize("number", [
    "0101990450007",  # valid date, wrong checksum
    "1503850451237",  # valid date, wrong checksum
    "1234567890123",  # random digits, month 34
    "3102990450001",  # 31 February
    "2902001412345",  # 29 February 2001 is not a leap year
    "0101030450004",  # born in 2030 (future)
])
def test_invalid_embg_is_not_detected(number):
    assert not is_valid_embg(number)
    assert "embg" not in types_in(f"Број: {number}")


def test_embg_inside_longer_number_is_not_detected():
    assert types_in("Референца 01019904500061") == []


# --------------------------------------------------
# PHONES
# --------------------------------------------------

@pytest.mark.parametrize("phone", [
    "+389 70 123 456",
    "+38970123456",
    "+389-70-123-456",
    "00389 70 123 456",
    "+389 (0)70 123 456",
    "070 123 456",
    "070-123-456",
    "070/123-456",
    "070 12 34 56",
    "070123456",
    "078 555 666",
    "02 3123 456",
    "02/3123-456",
    "(02) 3123 456",
    "023123456",
    "+389 2 3123 456",
    "034 123 456",
    "047 123 456",
])
def test_macedonian_phone_is_detected(phone):
    entities = find_pii_entities(f"Јавете се на {phone} утре.")
    assert [(e["type"], e["value"]) for e in entities] == [("phone", phone)]


@pytest.mark.parametrize("text", [
    "Надоместокот е 500 EUR.",
    "Буџетот е 1 500 000 денари.",
    "Политиката важи од 2024 година.",
    "Според Член 5, став 2.",
    "Член 12 од Законот за работни односи.",
    "Рокот е 01.03.2024.",
    "Рокот е 02/03/2024.",
    "Рокот е 07-03-2024 во 10:30.",
    "Состанокот е на 15.03.2024 во 10 часот.",
    "Каматата е 0,5% годишно.",
    "Стандард ISO/IEC 27001:2013.",
    "Фактура бр. 2024-001234.",
    "05 123 456",       # 05 is not a Macedonian area code
    "0800 12 345",      # toll-free, not a personal number
    "+1 555 123 4567",  # not a Macedonian number
])
def test_non_pii_numbers_are_not_detected(text):
    result = detect_pii(text)
    assert result["entities"] == []
    assert result["risk_level"] == "low"


# --------------------------------------------------
# IBAN
# --------------------------------------------------

@pytest.mark.parametrize("iban", [
    "MK07250120000058984",
    "MK07 2501 2000 0058 984",
])
def test_mk_iban_is_detected(iban):
    assert detect_pii(f"Сметка: {iban}.")["detected"] == {"iban": [iban]}


@pytest.mark.parametrize("text", [
    "MK0725012000005898",          # one character short
    "MK07 2501 2000 0058 98412",   # too long
    "DE89 3704 0044 0532 0130 00",  # not an MK IBAN
])
def test_invalid_or_foreign_iban_is_not_detected(text):
    assert "iban" not in types_in(text)


# --------------------------------------------------
# EXISTING DETECTION (email, EMP-ID)
# --------------------------------------------------

def test_email_is_detected():
    result = detect_pii("What is the policy for ana.petreska@pharmatech.mk?")
    assert result["detected"] == {"email": ["ana.petreska@pharmatech.mk"]}


def test_email_with_digits_is_one_entity():
    assert types_in("Пиши на ana.070123456@firma.mk") == ["email"]


@pytest.mark.parametrize("employee_id", ["EMP-12345", "EMP-TEST-1042"])
def test_employee_id_is_detected(employee_id):
    assert detect_pii(f"Check employee {employee_id}.")["detected"] == {
        "employee_id": [employee_id]
    }


def test_question_without_pii():
    result = detect_pii("What is the IT security policy?")
    assert result == {
        "contains_pii": False,
        "risk_level": "low",
        "detected": {},
        "entities": [],
    }


# --------------------------------------------------
# ENTITY POSITIONS (needed for masking)
# --------------------------------------------------

def test_entities_have_correct_positions_and_order():
    text = (
        "Вработен EMP-1042, ЕМБГ 0101990450006, тел. 070 123 456, "
        "е-пошта ana@firma.mk, сметка MK07 2501 2000 0058 984, "
        "според Член 5 добива 500 EUR."
    )
    entities = find_pii_entities(text)

    assert [e["type"] for e in entities] == [
        "employee_id", "embg", "phone", "email", "iban"
    ]
    for entity in entities:
        assert text[entity["start"]:entity["end"]] == entity["value"]
    assert entities == sorted(entities, key=lambda e: e["start"])
