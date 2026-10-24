import dataclasses

import pytest

from src import config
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
        evidence_count=2,
        context_sensitivity="internal",
        privacy_risk="low",
        language="en",
        complexity_level="low",
        allow_masked_cloud=True,
        route_mk_to_cloud=True,
    )
    inputs.update(overrides)
    return route_question(**inputs)


# --------------------------------------------------
# Each rule on its own
# --------------------------------------------------

@pytest.mark.parametrize("language", ["mk", "en"])
def test_rule1_no_evidence_calls_no_model(language):
    decision = route(evidence_count=0, language=language)
    assert decision == RoutingDecision(
        model=NO_MODEL,
        reason="No relevant evidence was found.",
        use_masking=False,
        answer=NOT_FOUND_MESSAGES[language],
    )


def test_rule2_confidential_context_goes_local():
    decision = route(context_sensitivity="confidential")
    assert decision.model == LOCAL_MODEL
    assert decision.reason == "Retrieved documents are confidential."
    assert not decision.use_masking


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


@pytest.mark.parametrize("sensitivity", ["public", "internal", ""])
def test_non_confidential_context_does_not_force_local(sensitivity):
    assert route(context_sensitivity=sensitivity, complexity_level="high").model == CLOUD_MODEL


# --------------------------------------------------
# Rule order: the first matching rule wins
# --------------------------------------------------

@pytest.mark.parametrize("name, overrides, model, reason", [
    # Rule 1 beats every other rule.
    ("no evidence + confidential + PII + mk + high",
     dict(evidence_count=0, context_sensitivity="confidential", privacy_risk="high",
          language="mk", complexity_level="high"),
     NO_MODEL, "No relevant evidence was found."),

    # Rule 2 beats rules 3, 4 and 5.
    ("confidential + Macedonian",
     dict(context_sensitivity="confidential", language="mk"),
     LOCAL_MODEL, "Retrieved documents are confidential."),
    ("confidential + PII (masking allowed)",
     dict(context_sensitivity="confidential", privacy_risk="high"),
     LOCAL_MODEL, "Retrieved documents are confidential."),
    ("confidential + high complexity",
     dict(context_sensitivity="confidential", complexity_level="high"),
     LOCAL_MODEL, "Retrieved documents are confidential."),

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
        dict(evidence_count=0, privacy_risk="high"),
        dict(context_sensitivity="confidential", privacy_risk="high"),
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
    inputs = dict(evidence_count=2, context_sensitivity="internal",
                  complexity_level="low")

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
    decision = route(language="mk")
    assert route(language="mk") == decision

    with pytest.raises(dataclasses.FrozenInstanceError):
        decision.model = LOCAL_MODEL


def test_inputs_are_keyword_only():
    with pytest.raises(TypeError):
        route_question(2, "internal", "low", "en", "low")
