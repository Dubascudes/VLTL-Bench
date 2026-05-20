"""
Prompt builder for the lifted NL -> lifted LTL translation task.

The model receives a lifted natural language sentence (with prop_i placeholders)
and must output the corresponding lifted LTL formula.
"""

TRANSLATION_SYSTEM = (
    "You are an expert in Linear Temporal Logic (LTL). "
    "Given a natural language specification using abstract propositions (prop_1, prop_2, etc.), "
    "translate it into an LTL formula using these operators:\n"
    "  globally (always), finally (eventually), next, until, implies, "
    "double_implies, and, or, not\n"
    "Respond with ONLY the LTL formula, nothing else."
)

# Few-shot examples covering a range of template patterns
TRANSLATION_EXAMPLES = [
    {
        "nl": "eventually, avoid prop_1.",
        "ltl": "finally ( not prop_1 )",
    },
    {
        "nl": "always avoid prop_1.",
        "ltl": "globally ( not prop_1 )",
    },
    {
        "nl": "eventually prop_1 and prop_2.",
        "ltl": "finally ( prop_1 and prop_2 )",
    },
    {
        "nl": "always maintain both prop_1 and prop_2.",
        "ltl": "globally ( prop_1 and prop_2 )",
    },
    {
        "nl": "prop_1 can only happen after prop_2.",
        "ltl": "not prop_1 until prop_2",
    },
    {
        "nl": "Globally, if prop_1 occurs then finally prop_2 happens.",
        "ltl": "globally ( prop_1 implies finally prop_2 )",
    },
    {
        "nl": "Once prop_1 has occurred, prop_2 will never occur again.",
        "ltl": "globally ( prop_1 implies next globally not prop_2 )",
    },
    {
        "nl": "prop_1 holds at all times.",
        "ltl": "globally prop_1",
    },
]


def build_translation_prompt(entry: dict) -> list:
    """Build a few-shot translation prompt from lifted NL to lifted LTL."""
    lifted_nl = " ".join(entry["lifted_sentence"])

    examples_text = "\n".join(
        f"NL: {ex['nl']}\nLTL: {ex['ltl']}" for ex in TRANSLATION_EXAMPLES
    )

    user_content = (
        f"Examples:\n{examples_text}\n\n"
        f"NL: {lifted_nl}\n"
        f"LTL:"
    )

    return [
        {"role": "system", "content": TRANSLATION_SYSTEM},
        {"role": "user", "content": user_content},
    ]
