import dataclasses

import pytest

from src import config, rag
from src.router import (
    CLOUD_MODEL,
    LOCAL_MODEL,
    NO_MODEL,
    NOT_FOUND_MESSAGES,
    RoutingDecision,
    route_question,
)


def route(**overrides) -> RoutingDecision:
    """
    Route a question that matches no rule except the last one:
    evidence found, internal documents, no PII, English, low complexity.
    Flags are passed explicitly so the tests do not depend on config.
    """
    inputs = dict(
        chunk_sensitivities=["internal", "internal"],
        privacy_risk="low",
        language="en",
        complexity_level="low",
        allow_masked_cloud=True,
        route_mk_to_cloud=True,
    )
    inputs.update(overrides)
    return route_question(**inputs)


EXCLUDED_ONE = " 1 confidential chunk(s) excluded from cloud context."


# --------------------------------------------------
# Each rule on its own
# --------------------------------------------------

@pytest.mark.parametrize("language", ["mk", "en"])
def test_rule1_no_evidence_calls_no_model(language):
    decision = route(chunk_sensitivities=[], language=language)
    assert decision == RoutingDecision(
        model=NO_MODEL,
        reason="No relevant evidence was found.",
        use_masking=False,
        answer=NOT_FOUND_MESSAGES[language],
    )


@pytest.mark.parametrize("sensitivities", [
    ["confidential"],
    ["confidential", "internal"],
    ["confidential", "public", "confidential"],
])
def test_rule2_top_chunk_confidential_goes_local(sensitivities):
    decision = route(chunk_sensitivities=sensitivities)
    assert decision == RoutingDecision(
        model=LOCAL_MODEL,
        reason="The most relevant document is confidential.",
    )


def test_rule3_pii_goes_to_cloud_with_masking():
    decision = route(privacy_risk="high")
    assert decision == RoutingDecision(
        model=CLOUD_MODEL,
        reason="Personal data masked before sending to cloud.",
        use_masking=True,
    )


def test_rule3_pii_goes_local_when_masked_cloud_is_off():
    decision = route(privacy_risk="high", allow_masked_cloud=False)
    assert decision.model == LOCAL_MODEL
    assert decision.reason == "Privacy risk is not low."
    assert not decision.use_masking


def test_rule4_macedonian_goes_to_cloud():
    decision = route(language="mk")
    assert decision.model == CLOUD_MODEL
    assert decision.reason == (
        "Macedonian question: the cloud model gives more accurate Macedonian answers."
    )
    assert not decision.use_masking


def test_rule4_is_skipped_when_flag_is_off():
    decision = route(language="mk", route_mk_to_cloud=False)
    assert decision.model == LOCAL_MODEL
    assert decision.reason == "Low complexity question with relevant evidence."


@pytest.mark.parametrize("level", ["medium", "high"])
def test_rule5_medium_and_high_complexity_go_to_cloud(level):
    decision = route(complexity_level=level)
    assert decision.model == CLOUD_MODEL
    assert decision.reason.startswith(level.capitalize() + " complexity")
    assert not decision.use_masking


@pytest.mark.parametrize("level", ["low", "unknown"])
def test_rule6_everything_else_goes_local(level):
    decision = route(complexity_level=level)
    assert decision.model == LOCAL_MODEL
    assert decision.reason == "Low complexity question with relevant evidence."


@pytest.mark.parametrize("sensitivities", [["public"], ["internal", "public"], ["public", "internal"]])
def test_non_confidential_context_does_not_force_local(sensitivities):
    decision = route(chunk_sensitivities=sensitivities, complexity_level="high")
    assert decision.model == CLOUD_MODEL
    assert decision.excluded_confidential == 0
    assert "excluded" not in decision.reason


# --------------------------------------------------
# Lower-ranked confidential chunks
# --------------------------------------------------

@pytest.mark.parametrize("overrides, base_reason, use_masking", [
    (dict(privacy_risk="high"),
     "Personal data masked before sending to cloud.", True),
    (dict(language="mk"),
     "Macedonian question: the cloud model gives more accurate Macedonian answers.", False),
    (dict(complexity_level="high"),
     "High complexity question with relevant evidence and low privacy risk.", False),
])
def test_lower_ranked_confidential_chunk_is_excluded_and_rules_continue(
        overrides, base_reason, use_masking):
    decision = route(chunk_sensitivities=["internal", "confidential"], **overrides)
    assert decision == RoutingDecision(
        model=CLOUD_MODEL,
        reason=base_reason + EXCLUDED_ONE,
        use_masking=use_masking,
        excluded_confidential=1,
    )


def test_reason_counts_all_excluded_chunks():
    decision = route(
        chunk_sensitivities=["public", "confidential", "internal", "confidential"],
        complexity_level="medium",
    )
    assert decision.excluded_confidential == 2
    assert decision.reason.endswith(" 2 confidential chunk(s) excluded from cloud context.")


@pytest.mark.parametrize("overrides", [
    dict(),                                              # rule 6
    dict(privacy_risk="high", allow_masked_cloud=False),  # rule 3, local
    dict(language="mk", route_mk_to_cloud=False),         # rule 4 off, rule 6
])
def test_local_decision_keeps_confidential_chunks(overrides):
    decision = route(chunk_sensitivities=["internal", "confidential"], **overrides)
    assert decision.model == LOCAL_MODEL
    assert decision.excluded_confidential == 0
    assert "excluded" not in decision.reason


# --------------------------------------------------
# Rule order: the first matching rule wins
# --------------------------------------------------

@pytest.mark.parametrize("name, overrides, model, reason", [
    # Rule 1 beats every other rule.
    ("no evidence + PII + mk + high",
     dict(chunk_sensitivities=[], privacy_risk="high", language="mk", complexity_level="high"),
     NO_MODEL, "No relevant evidence was found."),

    # Rule 2 beats rules 3, 4 and 5.
    ("top confidential + Macedonian",
     dict(chunk_sensitivities=["confidential", "public"], language="mk"),
     LOCAL_MODEL, "The most relevant document is confidential."),
    ("top confidential + PII (masking allowed)",
     dict(chunk_sensitivities=["confidential"], privacy_risk="high"),
     LOCAL_MODEL, "The most relevant document is confidential."),
    ("top confidential + high complexity",
     dict(chunk_sensitivities=["confidential", "internal"], complexity_level="high"),
     LOCAL_MODEL, "The most relevant document is confidential."),

    # A lower-ranked confidential chunk does not trigger rule 2.
    ("second chunk confidential + Macedonian",
     dict(chunk_sensitivities=["public", "confidential"], language="mk"),
     CLOUD_MODEL,
     "Macedonian question: the cloud model gives more accurate Macedonian answers." + EXCLUDED_ONE),

    # Rule 3 beats rules 4 and 5, also when it keeps the question local.
    ("PII + Macedonian",
     dict(privacy_risk="high", language="mk"),
     CLOUD_MODEL, "Personal data masked before sending to cloud."),
    ("PII + Macedonian, masked cloud off",
     dict(privacy_risk="high", language="mk", allow_masked_cloud=False),
     LOCAL_MODEL, "Privacy risk is not low."),
    ("PII + high complexity, masked cloud off",
     dict(privacy_risk="high", complexity_level="high", allow_masked_cloud=False),
     LOCAL_MODEL, "Privacy risk is not low."),

    # Rule 4 beats rule 5.
    ("Macedonian + high complexity",
     dict(language="mk", complexity_level="high"),
     CLOUD_MODEL, "Macedonian question: the cloud model gives more accurate Macedonian answers."),
])
def test_rule_order(name, overrides, model, reason):
    decision = route(**overrides)
    assert (decision.model, decision.reason) == (model, reason), name


def test_only_masked_cloud_decisions_use_masking():
    for overrides in [
        dict(chunk_sensitivities=[], privacy_risk="high"),
        dict(chunk_sensitivities=["confidential"], privacy_risk="high"),
        dict(privacy_risk="high", allow_masked_cloud=False),
        dict(language="mk"),
        dict(complexity_level="high"),
        dict(),
    ]:
        assert not route(**overrides).use_masking, overrides


# --------------------------------------------------
# Config flags and purity
# --------------------------------------------------

def test_flags_default_to_config(monkeypatch):
    monkeypatch.setattr(config, "ALLOW_MASKED_CLOUD", False)
    monkeypatch.setattr(config, "ROUTE_MK_TO_CLOUD", False)
    inputs = dict(chunk_sensitivities=["internal"], complexity_level="low")

    assert route_question(privacy_risk="high", language="en", **inputs).model == LOCAL_MODEL
    assert route_question(privacy_risk="low", language="mk", **inputs).model == LOCAL_MODEL

    monkeypatch.setattr(config, "ALLOW_MASKED_CLOUD", True)
    monkeypatch.setattr(config, "ROUTE_MK_TO_CLOUD", True)

    assert route_question(privacy_risk="high", language="en", **inputs).use_masking
    assert route_question(privacy_risk="low", language="mk", **inputs).model == CLOUD_MODEL


def test_config_defaults():
    assert config.ALLOW_MASKED_CLOUD is True
    assert config.ROUTE_MK_TO_CLOUD is True


def test_same_inputs_give_same_decision_and_decision_is_immutable():
    sensitivities = ["internal", "confidential"]
    decision = route(chunk_sensitivities=sensitivities, language="mk")
    assert route(chunk_sensitivities=sensitivities, language="mk") == decision
    assert sensitivities == ["internal", "confidential"]  # input not modified

    with pytest.raises(dataclasses.FrozenInstanceError):
        decision.model = LOCAL_MODEL


def test_inputs_are_keyword_only():
    with pytest.raises(TypeError):
        route_question(["internal"], "low", "en", "low")


# --------------------------------------------------
# What is sent to Gemini
# --------------------------------------------------

CONFIDENTIAL_TEXT = "Плата на директорот: 250000 денари месечно."


def mixed_retrieval():
    """Top chunk internal, second chunk confidential, third public."""
    return {
        "documents": [[
            "При напуштање, вработениот ја враќа опремата.",
            CONFIDENTIAL_TEXT,
            "Лозинките мора да имаат најмалку 12 знаци.",
        ]],
        "metadatas": [[
            {"source": "it_policy.txt", "page": 0, "sensitivity": "internal"},
            {"source": "hr_policy.txt", "page": 0, "sensitivity": "confidential"},
            {"source": "information-security-policy-template.pdf", "page": 2,
             "sensitivity": "public"},
        ]],
        "distances": [[0.10, 0.15, 0.20]],
        "ids": [["it_0", "hr_0", "tpl_0"]],
    }


@pytest.fixture
def sent_to_cloud(monkeypatch):
    sent = []

    def fake_cloud(system_prompt, user_prompt):
        sent.append(system_prompt + "\n" + user_prompt)
        return "Одговор [S1]."

    monkeypatch.setattr(rag, "generate_cloud", fake_cloud)
    return sent


@pytest.mark.parametrize("mask_pii", [False, True])
def test_confidential_chunks_are_never_sent_to_gemini(sent_to_cloud, mask_pii):
    retrieval = mixed_retrieval()
    question = "Кои се обврските на вработениот EMP-1042 при напуштање?"

    decision = route_question(
        chunk_sensitivities=[rag.get_chunk_sensitivity(m) for m in retrieval["metadatas"][0]],
        privacy_risk="high" if mask_pii else "low",
        language="mk",
        complexity_level="low",
        allow_masked_cloud=True,
        route_mk_to_cloud=True,
    )
    assert decision.model == CLOUD_MODEL
    assert decision.excluded_confidential == 1

    prepared = rag.prepare_prompt(question, decision.model, retrieval,
                                  mask_pii=decision.use_masking)
    _, sources = rag.ask_question(question, decision.model, retrieval,
                                  mask_pii=decision.use_masking)

    assert len(sent_to_cloud) == 1
    sent = sent_to_cloud[0]
    assert CONFIDENTIAL_TEXT not in sent
    assert "250000" not in sent
    assert "hr_policy.txt" not in sent
    # The remaining chunks are still there.
    assert "ја враќа опремата" in sent and "12 знаци" in sent

    assert [s["source"] for s in prepared["excluded_sources"]] == ["hr_policy.txt"]
    assert "hr_policy.txt" not in [s["source"] for s in sources]


def test_cloud_prompt_excludes_confidential_even_if_top_ranked(sent_to_cloud):
    # Rule 2 keeps such questions local; rag still never sends the chunk.
    retrieval = mixed_retrieval()
    for key in ("documents", "metadatas", "distances", "ids"):
        retrieval[key][0].insert(0, retrieval[key][0].pop(1))

    rag.ask_question("Која е платата?", CLOUD_MODEL, retrieval)

    assert CONFIDENTIAL_TEXT not in sent_to_cloud[0]


def test_local_model_may_use_confidential_chunks(monkeypatch):
    received = []
    monkeypatch.setattr(rag, "generate_local",
                        lambda system, user, stream=False: received.append(user) or "ok")
    monkeypatch.setattr(rag, "LOCAL_MAX_CHUNKS", 3)

    _, sources = rag.ask_question("Која е платата?", LOCAL_MODEL, mixed_retrieval())

    assert CONFIDENTIAL_TEXT in received[0]
    assert "hr_policy.txt" in [s["source"] for s in sources]
