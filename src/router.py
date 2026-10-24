
def route_question(
    privacy_result: dict,
    complexity_result: dict,
    evidence_count: int
) -> dict:
    """
    Decide whether a question should be processed
    by the local or cloud LLM.
    """

    privacy_risk = privacy_result["risk_level"]
    complexity = complexity_result["complexity_level"]

    # Rule 1: Sensitive information must stay local.
    if privacy_risk != "low":
        return {
            "model": "Local (Ollama)",
            "reason": "Privacy risk is not low."
        }

    # Rule 2: No relevant evidence means no cloud call.
    if evidence_count == 0:
        return {
            "model": "Local (Ollama)",
            "reason": "No relevant evidence was found."
        }

    # Rule 3: Simple questions stay local.
    if complexity == "low":
        return {
            "model": "Local (Ollama)",
            "reason": "Low complexity question with relevant evidence."
        }

    # Rule 4: Medium and high complexity use cloud.
    if complexity in ("medium", "high"):
        return {
            "model": "Cloud (Gemini)",
            "reason": (
                f"{complexity.capitalize()} complexity question "
                "with relevant evidence and low privacy risk."
            )
        }

    # Safety fallback
    return {
        "model": "Local (Ollama)",
        "reason": "Unrecognized complexity; using local processing."
    }
