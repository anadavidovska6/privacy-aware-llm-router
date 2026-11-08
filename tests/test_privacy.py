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


# --------------------------------------------------
# ROLE MAILBOXES
# --------------------------------------------------

@pytest.mark.parametrize("email", [
    "incident-response@gitlab.com",
    "security@firma.mk",
    "leaves@gitlab.com",
    "panic@gitlab.com",
    "support@firma.mk",
    "hr@firma.mk",
    "info@firma.mk",
    "privacy@firma.mk",
    "LeaveSupport@ourtilt.com",      # camelCase
    "people_operations@gitlab.com",  # underscore
    "gitlab-laptop-recovery@gitlab.com",
    "CLO@gitlab.com",
])
def test_role_mailbox_is_not_personal_data(email):
    result = detect_pii(f"Пиши на {email} за помош.")
    assert result["contains_pii"] is False
    assert result["risk_level"] == "low"


@pytest.mark.parametrize("email", [
    "marko@firma.mk",
    "ana.petreska@pharmatech.mk",
    "rallen@gitlab.com",        # initial + surname
    "marko.security@firma.mk",  # a name next to a role word
    "hr.marko@firma.mk",
    "security2@firma.mk",       # digits are not a role word
])
def test_personal_email_is_still_detected(email):
    assert types_in(f"Пиши на {email} за помош.") == ["email"]


def test_role_and_personal_mailbox_in_one_text():
    text = "Пријави на security@firma.mk или на marko@firma.mk."
    assert [e["value"] for e in find_pii_entities(text)] == ["marko@firma.mk"]


def test_personal_email_is_masked_but_role_mailbox_is_kept():
    from src.masking import mask_texts
    [masked], mapping = mask_texts(["Пиши на marko@firma.mk или info@firma.mk."])
    assert masked == "Пиши на [EMAIL_1] или info@firma.mk."
    assert mapping == {"[EMAIL_1]": "marko@firma.mk"}


def test_role_mailbox_words_are_configurable(monkeypatch):
    from src import config
    assert types_in("Пиши на facilities@firma.mk") == ["email"]
    monkeypatch.setattr(config, "ROLE_MAILBOX_WORDS", config.ROLE_MAILBOX_WORDS | {"facilities"})
    assert types_in("Пиши на facilities@firma.mk") == []


def test_chunk_with_only_role_mailboxes_keeps_its_label():
    from src import rag
    chunk = "Report the incident to incident-response@gitlab.com and panic@gitlab.com."
    assert rag.chunk_sensitivity(chunk, "internal") == "internal"
    assert rag.chunk_sensitivity("Contact rallen@gitlab.com.", "internal") == "confidential"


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
