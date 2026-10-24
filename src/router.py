from dataclasses import dataclass

from src import config

LOCAL_MODEL = "Local (Ollama)"
CLOUD_MODEL = "Cloud (Gemini)"
NO_MODEL = "None"

NOT_FOUND_MESSAGES = {
    "mk": "Не се пронајдени доволно релевантни информации во интерните документи.",
    "en": "No sufficiently relevant information was found in the internal documents.",
}


@dataclass(frozen=True)
class RoutingDecision:
    model: str                 # LOCAL_MODEL, CLOUD_MODEL or NO_MODEL
    reason: str
    use_masking: bool = False  # mask personal data before the cloud call
    answer: str | None = None  # set when no model is called


def route_question(
    *,
    evidence_count: int,
    context_sensitivity: str,
    privacy_risk: str,
    language: str,
    complexity_level: str,
    allow_masked_cloud: bool | None = None,
    route_mk_to_cloud: bool | None = None,
) -> RoutingDecision:
    """
    Decide which model answers a question. The first matching rule wins.

    context_sensitivity is the highest sensitivity label among the
    retrieved chunks ("" when there are none). The two flags default
    to the values in src/config.py; pass them to compare settings
    in the evaluation.
    """
    if allow_masked_cloud is None:
        allow_masked_cloud = config.ALLOW_MASKED_CLOUD
    if route_mk_to_cloud is None:
        route_mk_to_cloud = config.ROUTE_MK_TO_CLOUD

    # Rule 1: No relevant evidence means no model is called.
    if evidence_count == 0:
        return RoutingDecision(
            model=NO_MODEL,
            reason="No relevant evidence was found.",
            answer=NOT_FOUND_MESSAGES.get(language, NOT_FOUND_MESSAGES["en"]),
        )

    # Rule 2: Confidential documents never leave the machine,
    # not even masked.
    if context_sensitivity == "confidential":
        return RoutingDecision(
            model=LOCAL_MODEL,
            reason="Retrieved documents are confidential.",
        )

    # Rule 3: Personal data in the question is masked before the
    # cloud call, or the question stays local.
    if privacy_risk != "low":
        if allow_masked_cloud:
            return RoutingDecision(
                model=CLOUD_MODEL,
                reason="Personal data masked before sending to cloud.",
                use_masking=True,
            )
        return RoutingDecision(
            model=LOCAL_MODEL,
            reason="Privacy risk is not low.",
        )

    # Rule 4: The cloud model gives better Macedonian answers.
    if language == "mk" and route_mk_to_cloud:
        return RoutingDecision(
            model=CLOUD_MODEL,
            reason="Macedonian question: the cloud model gives more accurate Macedonian answers.",
        )

    # Rule 5: Medium and high complexity use the cloud.
    if complexity_level in ("medium", "high"):
        return RoutingDecision(
            model=CLOUD_MODEL,
            reason=(
                f"{complexity_level.capitalize()} complexity question "
                "with relevant evidence and low privacy risk."
            ),
        )

    # Rule 6: Everything else stays local.
    return RoutingDecision(
        model=LOCAL_MODEL,
        reason="Low complexity question with relevant evidence.",
    )
