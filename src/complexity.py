
import re

from src.config import HIGH_COMPLEXITY_SCORE, MEDIUM_COMPLEXITY_SCORE


def analyze_complexity(question: str) -> dict:
    """
    Analyze the complexity of a user question in English or Macedonian.

    Returns:
        complexity_level: low, medium, or high
        score: numerical complexity score
        reasons: reasons that contributed to the score
    """

    question = question.strip().lower()
    question = re.sub(r"\s+", " ", question)

    score = 0
    reasons = []

    # --------------------------------
    # 1. Question length
    # --------------------------------
    word_count = len(question.split())

    if word_count > 30:
        score += 2
        reasons.append("Long question / Долго прашање")

    elif word_count > 15:
        score += 1
        reasons.append("Moderately long question / Средно долго прашање")

    # --------------------------------
    # 2. Comparison questions
    # --------------------------------
    comparison_patterns = [
        r"\bcompare\b",
        r"\bcomparison\b",
        r"\bdifference(?:s)?\b",
        r"\bsimilarities\b",
        r"\bversus\b",
        r"\bvs\.?\b",
        r"спореди",
        r"споредба",
        r"разлик(?:а|и|ите)\b",
        r"сличност(?:и|ите)?\b",
        r"наспроти",
        r"според",
    ]

    if any(re.search(pattern, question) for pattern in comparison_patterns):
        score += 2
        reasons.append("Comparison task / Задача за споредба")

    # --------------------------------
    # 3. Multiple questions or tasks
    # --------------------------------
    question_marks = question.count("?")
    multiple_task_patterns = [
        r"\band explain\b",
        r"\band compare\b",
        r"\band analyze\b",
        r"\band analyse\b",
        r"\band recommend\b",
        r"\band evaluate\b",
        r"\bи објасни\b",
        r"\bи спореди\b",
        r"\bи анализирај\b",
        r"\bи препорачај\b",
        r"\bи процени\b",
    ]

    if question_marks > 1:
        score += 2
        reasons.append("Multiple questions / Повеќе прашања")

    elif any(
        re.search(pattern, question)
        for pattern in multiple_task_patterns
    ):
        score += 1
        reasons.append("Multiple tasks / Повеќе задачи")

    # --------------------------------
    # 4. Analytical keywords
    # --------------------------------
    analytical_patterns = [
        r"\banaly[sz]e\b",
        r"\bevaluate\b",
        r"\bsummarize\b",
        r"\bsummarise\b",
        r"\brecommend\b",
        r"\bimpact\b",
        r"\brelationship\b",
        r"\breason(?:s)?\b",
        r"\bcause(?:s)?\b",
        r"\beffect(?:s)?\b",
        r"\bjustify\b",
        r"\bassess\b",
        r"анализирај",
        r"анализира",
        r"евалуирај",
        r"процени",
        r"сумирај",
        r"сумира",
        r"препорачај",
        r"препорача",
        r"влијани",
        r"однос(?:от|и|ите)?\b",
        r"причин(?:а|и|ите)\b",
        r"објасни",
        r"образложи",
        r"процен(?:и|ка|кај)\b",
    ]

    if any(re.search(pattern, question) for pattern in analytical_patterns):
        score += 2
        reasons.append("Analytical task / Аналитичка задача")

    # --------------------------------
    # 5. Multi-document indicators
    # --------------------------------
    multi_document_patterns = [
        r"\bacross documents\b",
        r"\ball documents\b",
        r"\bmultiple documents\b",
        r"\bdifferent documents\b",
        r"\bmultiple policies\b",
        r"\bdifferent policies\b",
        r"\bseveral reports\b",
        r"\bfrom all files\b",
        r"сите документи",
        r"повеќе документи",
        r"различни документи",
        r"меѓу документите",
        r"низ документите",
        r"сите политики",
        r"различни политики",
        r"повеќе политики",
        r"сите извештаи",
        r"повеќе извештаи",
    ]

    if any(
        re.search(pattern, question)
        for pattern in multi_document_patterns
    ):
        score += 1
        reasons.append("Multi-document task / Задача со повеќе документи")

    # --------------------------------
    # 6. Determine complexity level
    # --------------------------------
    if score >= HIGH_COMPLEXITY_SCORE:
        complexity_level = "high"

    elif score >= MEDIUM_COMPLEXITY_SCORE:
        complexity_level = "medium"

    else:
        complexity_level = "low"

    return {
        "complexity_level": complexity_level,
        "score": score,
        "reasons": reasons
    }


# --------------------------------
# Test questions
# --------------------------------
if __name__ == "__main__":

    test_questions = [
        # English
        "What is the IT security policy?",
        "What are the IT security policies?",
        "Compare the IT security policy with the employee onboarding policy.",
        (
            "Analyze the differences between the IT security policy "
            "and the employee onboarding policy and explain their "
            "potential impact on new employees."
        ),
        (
            "Summarize all documents and recommend three improvements "
            "to the security program."
        ),

        # Macedonian
        "Кој ја одржува безбедносната политика?",
        "Кои се одговорностите на безбедносниот сопственик?",
        (
            "Спореди ги одговорностите на Executive sponsor "
            "и Security and compliance owner."
        ),
        (
            "Анализирај ги разликите меѓу безбедносната политика "
            "и политиката за воведување нови вработени и објасни "
            "го нивното потенцијално влијание."
        ),
        (
            "Сумирај ги сите документи и препорачај три подобрувања "
            "на безбедносната програма."
        ),
    ]

    for question in test_questions:
        result = analyze_complexity(question)

        print("\nQuestion:", question)
        print("Complexity:", result["complexity_level"])
        print("Score:", result["score"])
        print("Reasons:", result["reasons"])
