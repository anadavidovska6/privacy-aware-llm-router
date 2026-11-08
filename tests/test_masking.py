import csv

import pytest

from src import logger, rag
from src.masking import mask, mask_texts, unmask
from src.privacy import find_pii_entities


def mask_detected(text, mapping=None):
    return mask(text, find_pii_entities(text), mapping)


# --------------------------------------------------
# mask / unmask
# --------------------------------------------------

def test_mask_replaces_each_type_with_a_placeholder():
    text = ("EMP-1042, ana@firma.mk, 0101990450006, "
            "070 123 456, MK07 2501 2000 0058 984")
    masked, mapping = mask_detected(text)

    assert masked == "[EMPLOYEE_ID_1], [EMAIL_1], [EMBG_1], [PHONE_1], [IBAN_1]"
    assert mapping == {
        "[EMPLOYEE_ID_1]": "EMP-1042",
        "[EMAIL_1]": "ana@firma.mk",
        "[EMBG_1]": "0101990450006",
        "[PHONE_1]": "070 123 456",
        "[IBAN_1]": "MK07 2501 2000 0058 984",
    }


def test_same_value_gets_same_placeholder_and_numbers_follow_reading_order():
    masked, mapping = mask_detected("a@x.mk, b@x.mk, a@x.mk")
    assert masked == "[EMAIL_1], [EMAIL_2], [EMAIL_1]"
    assert mapping == {"[EMAIL_1]": "a@x.mk", "[EMAIL_2]": "b@x.mk"}


def test_shared_mapping_across_question_and_chunks():
    question, mapping = mask_detected("Обврски на EMP-1042?")
    chunks, mapping = mask_texts(
        ["EMP-1042 враќа лаптоп.", "EMP-2000 и EMP-1042 потпишуваат."],
        mapping,
    )

    assert question == "Обврски на [EMPLOYEE_ID_1]?"
    assert chunks == [
        "[EMPLOYEE_ID_1] враќа лаптоп.",
        "[EMPLOYEE_ID_2] и [EMPLOYEE_ID_1] потпишуваат.",
    ]
    assert mapping == {"[EMPLOYEE_ID_1]": "EMP-1042", "[EMPLOYEE_ID_2]": "EMP-2000"}


def test_mask_does_not_modify_the_given_mapping():
    _, first = mask_detected("a@x.mk")
    mask_detected("b@x.mk", first)
    assert first == {"[EMAIL_1]": "a@x.mk"}


def test_text_without_pii_is_unchanged():
    assert mask_detected("Според Член 5, 500 EUR.") == ("Според Член 5, 500 EUR.", {})


def test_unmask_restores_real_values():
    mapping = {"[EMPLOYEE_ID_1]": "EMP-1042", "[EMAIL_1]": "ana@firma.mk"}
    answer = "Вработениот [EMPLOYEE_ID_1] пишува на [EMAIL_1] [S1]."
    assert unmask(answer, mapping) == "Вработениот EMP-1042 пишува на ana@firma.mk [S1]."


def test_unmask_handles_missing_brackets_and_keeps_unknown_placeholders():
    mapping = {"[EMAIL_1]": "a@x.mk", "[EMAIL_10]": "j@x.mk"}
    assert unmask("EMAIL_1, [EMAIL_10], [PHONE_3]", mapping) == "a@x.mk, j@x.mk, [PHONE_3]"


def test_mask_then_unmask_round_trip():
    text = "EMP-1042 (070 123 456) и EMP-1042"
    masked, mapping = mask_detected(text)
    assert unmask(masked, mapping) == text


# --------------------------------------------------
# Prompt sent to the cloud
# --------------------------------------------------

def test_masked_prompt_contains_no_real_values(monkeypatch):
    retrieval = {
        "documents": [["При напуштање, EMP-1042 го враќа лаптопот на ana.petreska@firma.mk."]],
        "metadatas": [[{"source": "it_policy.txt", "page": 0}]],
        "distances": [[0.1]],
        "ids": [["it_0"]],
    }
    sent = {}

    def fake_cloud(system_prompt, user_prompt):
        sent["system"], sent["user"] = system_prompt, user_prompt
        return "[EMPLOYEE_ID_1] го враќа лаптопот, пишува на [EMAIL_1] [S1]."

    monkeypatch.setattr(rag, "generate_cloud", fake_cloud)

    question = "Кои се обврските на вработениот EMP-1042 при напуштање на компанијата?"
    answer, _ = rag.ask_question(question, "Cloud (Gemini)", retrieval, mask_pii=True)

    assert "EMP-1042" not in sent["user"] and "ana.petreska@firma.mk" not in sent["user"]
    assert "[EMPLOYEE_ID_1]" in sent["user"] and "[EMAIL_1]" in sent["user"]
    assert "[EMAIL_1] must be kept exactly as written" not in sent["user"]
    assert answer == "EMP-1042 го враќа лаптопот, пишува на ana.petreska@firma.mk [S1]."


@pytest.mark.parametrize("language", ["mk", "en"])
def test_system_prompts_mention_placeholders(language):
    assert "[EMAIL_1]" in rag.SYSTEM_PROMPTS[language]


# --------------------------------------------------
# Logging
# --------------------------------------------------

def test_log_has_masked_count_but_no_real_values(tmp_path):
    log_file = tmp_path / "log.csv"
    logger.log_event({
        "masked_entities": 2,
        "routing_reason": "Personal data masked before sending to cloud.",
        "fallback_reason": "Gemini error for EMP-1042 / ana@firma.mk",
    }, log_file)

    content = log_file.read_text(encoding="utf-8")
    assert "EMP-1042" not in content and "ana@firma.mk" not in content

    row = next(csv.DictReader(log_file.open(encoding="utf-8")))
    assert row["masked_entities"] == "2"


def test_log_keeps_sent_and_retrieved_sensitivity_apart(tmp_path):
    log_file = tmp_path / "log.csv"
    logger.log_event({
        "context_sensitivity": "internal",
        "retrieved_sensitivity": "confidential",
        "excluded_confidential": 1,
    }, log_file)

    row = next(csv.DictReader(log_file.open(encoding="utf-8")))
    assert row["context_sensitivity"] == "internal"
    assert row["retrieved_sensitivity"] == "confidential"


def test_log_with_old_columns_is_moved_aside(tmp_path):
    log_file = tmp_path / "log.csv"
    log_file.write_text("timestamp,privacy_risk\nx,low\n", encoding="utf-8")

    logger.log_event({"privacy_risk": "low"}, log_file)

    assert next(csv.reader(log_file.open(encoding="utf-8"))) == logger.FIELDS
    assert len(list(tmp_path.glob("log_until_*.csv"))) == 1
