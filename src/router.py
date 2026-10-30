from dataclasses import dataclass, replace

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
    model: str                     # LOCAL_MODEL, CLOUD_MODEL or NO_MODEL
    reason: str
    use_masking: bool = False      # mask personal data before the cloud call
    answer: str | None = None      # set when no model is called
    excluded_confidential: int = 0  # confidential chunks left out of the cloud context


def route_question(
    *,
    chunk_sensitivities: list[str],
    privacy_risk: str,
    language: str,
    complexity_level: str,
    allow_masked_cloud: bool | None = None,
    route_mk_to_cloud: bool | None = None,
) -> RoutingDecision:
    """
    Decide which model answers a question. The first matching rule wins.

    chunk_sensitivities holds the sensitivity label of each relevant
    chunk, most relevant first (empty when nothing was relevant).
    The two flags default to the values in src/config.py; pass them
    to compare settings in the evaluation.
    """
    if allow_masked_cloud is None:
        allow_masked_cloud = config.ALLOW_MASKED_CLOUD
    if route_mk_to_cloud is None:
        route_mk_to_cloud = config.ROUTE_MK_TO_CLOUD

    # Rule 1: No relevant evidence means no model is called.
    if not chunk_sensitivities:
        return RoutingDecision(
            model=NO_MODEL,
            reason="No relevant evidence was found.",
            answer=NOT_FOUND_MESSAGES.get(language, NOT_FOUND_MESSAGES["en"]),
        )

    # Rule 2: When the best evidence is confidential, the answer depends
    # on it, so the question stays local.
    if chunk_sensitivities[0] == "confidential":
        return RoutingDecision(
            model=LOCAL_MODEL,
            reason="The most relevant document is confidential.",
        )

    decision = _route_by_question(
        privacy_risk, language, complexity_level,
        allow_masked_cloud, route_mk_to_cloud,
    )

    # Lower-ranked confidential chunks are left out of the cloud context.
    # A local answer may still use them.
    excluded = chunk_sensitivities.count("confidential")
    if decision.model == CLOUD_MODEL and excluded:
        decision = replace(
            decision,
            reason=f"{decision.reason} {excluded} confidential chunk(s) excluded from cloud context.",
            excluded_confidential=excluded,
        )

    return decision


def cloud_escalation(
    *,
    chunk_sensitivities: list[str],
    privacy_risk: str,
    allow_masked_cloud: bool | None = None,
) -> RoutingDecision | None:
    """
    Decide whether a local answer that failed verification may be sent
    to the cloud. Returns the cloud decision, or None when the routing
    rules do not allow the cloud: no evidence, a confidential top chunk,
    or personal data while masked cloud calls are switched off.
    Lower-ranked confidential chunks are excluded and personal data is
    masked, as for a question routed to the cloud directly.
    """
    if allow_masked_cloud is None:
        allow_masked_cloud = config.ALLOW_MASKED_CLOUD

    if not chunk_sensitivities or chunk_sensitivities[0] == "confidential":
        return None

    use_masking = privacy_risk != "low"
    if use_masking and not allow_masked_cloud:
        return None

    reason = "Local answer failed verification."
    if use_masking:
        reason += " Personal data masked before sending to cloud."

    excluded = chunk_sensitivities.count("confidential")
    if excluded:
        reason += f" {excluded} confidential chunk(s) excluded from cloud context."

    return RoutingDecision(
        model=CLOUD_MODEL,
        reason=reason,
        use_masking=use_masking,
        excluded_confidential=excluded,
    )


def _route_by_question(
    privacy_risk: str,
    language: str,
    complexity_level: str,
    allow_masked_cloud: bool,
    route_mk_to_cloud: bool,
) -> RoutingDecision:
    """Rules 3-6, which look only at the question."""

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
