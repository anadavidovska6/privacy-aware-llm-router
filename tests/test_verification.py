import pytest

from src.router import CLOUD_MODEL, cloud_escalation
from src.verification import verify_answer, verify_prepared


def context(*chunks: str) -> str:
    """Build a context the way rag.prepare_prompt does."""
    return "\n\n---\n\n".join(
        f"[S{index}] Source: doc{index}.txt\n{text}"
        for index, text in enumerate(chunks, start=1)
    )


MK_QUESTION = "Колку дена годишен одмор имаат вработените?"
MK_CONTEXT = context(
    "Секој вработен има право на 20 работни дена платен годишен одмор. "
    "Неискористениот одмор може да се пренесе до 30 јуни наредната година.",
    "Барањето за одмор се поднесува најмалку 5 дена однапред.",
)

EN_QUESTION = "How should security incidents be reported?"
EN_CONTEXT = context(
    "Employees must report security incidents within 24 hours through "
    "[Security reporting channel]. The [Security owner role] reviews each report.",
)


def failures(answer, question=MK_QUESTION, ctx=MK_CONTEXT) -> list[str]:
    return verify_answer(answer, question, ctx).failures


def assert_fails(answer, check, question=MK_QUESTION, ctx=MK_CONTEXT):
    result = verify_answer(answer, question, ctx)
    assert not result.passed
    assert any(f.startswith(check) for f in result.failures), result.failures


# --------------------------------------------------
# Good answers pass
# --------------------------------------------------

@pytest.mark.parametrize("answer", [
    "Вработените имаат право на 20 работни дена платен годишен одмор [S1].",
    "Вработените имаат 20 работни дена одмор [S1], а барањето се поднесува 5 дена однапред [S2].",
    "Секој вработен има 20 дена одмор [S1, S2].",
    "Одговорен е сопственикот на безбедноста (Security owner) [S1], според ISO стандардот.",
    "1. Годишен одмор: 20 дена [S1].\n2. Пренос: до 30 јуни [S1].",
    # A partial answer that cites a source and says one detail is missing.
    "Вработените имаат 20 дена одмор [S1]. Платеното отсуство не е наведено во документите.",
])
def test_good_macedonian_answers_pass(answer):
    assert failures(answer) == []


@pytest.mark.parametrize("answer", [
    "Incidents must be reported within 24 hours [S1].",
    # The answer the new prompt rule asks for.
    "The document is a template and does not specify the reporting channel [S1].",
    "The document is a template: the channel is given only as "
    "[Security reporting channel] [S1].",
])
def test_good_english_answers_pass(answer):
    assert failures(answer, EN_QUESTION, EN_CONTEXT) == []


# --------------------------------------------------
# Real bad answers from earlier tests
# --------------------------------------------------

def test_english_word_in_macedonian_answer_fails():
    assert_fails(
        "Company екипите се одговорни за безбедноста на информациите [S1].",
        "language: English words outside parentheses: Company",
    )


def test_false_not_found_fails():
    assert_fails(
        "Оваа информација не е наведена во достапните документи.",
        "false not found",
    )


def test_template_placeholder_repeated_as_value_fails():
    assert_fails(
        "Security incidents must be reported within 24 hours through "
        "[Security reporting channel] [S1].",
        "template placeholder repeated as a value: [Security reporting channel]",
        EN_QUESTION, EN_CONTEXT,
    )


# --------------------------------------------------
# Language
# --------------------------------------------------

def test_english_answer_to_macedonian_question_fails():
    assert_fails("Employees get 20 days of annual leave [S1].",
                 "language: the answer is not in Macedonian")


def test_macedonian_answer_to_english_question_fails():
    assert_fails("Инцидентите се пријавуваат во рок од 24 часа [S1].",
                 "language: Cyrillic", EN_QUESTION, EN_CONTEXT)


def test_mixed_script_word_fails():
    assert_fails("Вработените имаат 20 дена одмор според policyта [S1].",
                 "language: words mixing Cyrillic and Latin letters: policyта")


def test_bulgarian_or_russian_letters_fail():
    assert_fails("Служителите имат 20 дни отпуск всяка година [S1].",
                 "language: letters that are not Macedonian")


def test_english_terms_in_parentheses_and_acronyms_are_allowed():
    answer = ("Политиката ја одржува IT одделот (Information Security Policy, "
              "hr_policy.txt) [S1]; прашања на it@company.com, 20 дена [S1].")
    assert failures(answer) == []


# --------------------------------------------------
# Citations
# --------------------------------------------------

def test_answer_without_citation_fails():
    assert_fails("Вработените имаат 20 дена одмор.", "citations: no [S#] citation")


def test_citation_not_in_context_fails():
    assert_fails("Вработените имаат 20 дена одмор [S3].",
                 "citations: cited sources not in the context: S3")


def test_not_found_without_context_is_not_a_failure():
    assert failures("Оваа информација не е наведена во достапните документи.",
                    ctx="") == []


def test_english_false_not_found_fails():
    assert_fails("This information is not specified in the available documents.",
                 "false not found", EN_QUESTION, EN_CONTEXT)


# --------------------------------------------------
# Numbers
# --------------------------------------------------

@pytest.mark.parametrize("answer, number", [
    ("Вработените имаат 25 работни дена одмор [S1].", "25"),
    ("Одморот може да се пренесе до 31 јуни [S1].", "31"),
    ("Надоместокот е 10% од платата [S1].", "10"),
    ("Ова е уредено во Член 12 [S1].", "12"),
])
def test_number_not_in_context_fails(answer, number):
    result = verify_answer(answer, MK_QUESTION, MK_CONTEXT)
    assert f"numbers not in the context: {number}" in result.failures


def test_number_formats_match():
    ctx = context("Максималниот износ е 1.500 денари, а стапката 2,5 проценти.")
    answer = "Максималниот износ е 1,500 денари, а стапката 2.5 проценти [S1]."
    assert failures(answer, MK_QUESTION, ctx) == []


def test_number_from_question_is_allowed():
    question = "Дали вработениот со број 4821 има 20 дена одмор?"
    assert failures("Вработениот 4821 има 20 дена одмор [S1].", question) == []


# --------------------------------------------------
# Template and masking placeholders
# --------------------------------------------------

def test_masking_placeholders_are_not_template_placeholders():
    ctx = context("Contact [EMAIL_1] to report incidents within 24 hours.")
    answer = "Report incidents to [EMAIL_1] within 24 hours [S1]."
    assert failures(answer, EN_QUESTION, ctx) == []


def test_markdown_link_is_not_a_template_placeholder():
    answer = "Report incidents within 24 hours [S1], see [the portal](https://x.example)."
    assert failures(answer, EN_QUESTION, EN_CONTEXT) == []


def test_verify_prepared_unmasks_the_context():
    prepared = {
        "context": context("Call [PHONE_1] within 24 hours."),
        "mapping": {"[PHONE_1]": "070 123 456"},
    }
    answer = "Call 070 123 456 within 24 hours [S1]."
    assert verify_prepared(answer, EN_QUESTION, prepared).passed


def test_several_failures_are_all_reported():
    result = verify_answer("Company has 45 days [S4].", MK_QUESTION, MK_CONTEXT)
    checks = {f.split(":")[0] for f in result.failures}
    assert {"language", "citations", "numbers not in the context"} <= checks


# --------------------------------------------------
# Escalation rules
# --------------------------------------------------

def test_escalation_allowed_for_internal_top_chunk():
    decision = cloud_escalation(chunk_sensitivities=["internal"], privacy_risk="low")
    assert decision.model == CLOUD_MODEL
    assert not decision.use_masking


def test_no_escalation_when_top_chunk_is_confidential():
    assert cloud_escalation(chunk_sensitivities=["confidential", "internal"],
                            privacy_risk="low") is None


def test_no_escalation_without_evidence():
    assert cloud_escalation(chunk_sensitivities=[], privacy_risk="low") is None


def test_escalation_masks_pii_and_excludes_confidential_chunks():
    decision = cloud_escalation(chunk_sensitivities=["internal", "confidential"],
                                privacy_risk="high", allow_masked_cloud=True)
    assert decision.use_masking
    assert decision.excluded_confidential == 1


def test_no_escalation_with_pii_when_masked_cloud_is_off():
    assert cloud_escalation(chunk_sensitivities=["internal"], privacy_risk="high",
                            allow_masked_cloud=False) is None
