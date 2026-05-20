"""
Prompt builders for each evaluation stage, matching the paper's Appendix A.6 / A.7.
"""

import json
import yaml
from pathlib import Path

# ---------------------------------------------------------------------------
# Few-shot examples from Appendix A.7 (one list per scenario)
# ---------------------------------------------------------------------------

WAREHOUSE_EXAMPLES = [
    {
        "sentence": "The system must eventually, avoid prop_1",
        "prop_dict": {
            "prop_1": {
                "action_canon": "deliver",
                "action_ref": "drop off",
                "args_canon": ["sandwich", "loading_dock"],
                "args_ref": ["square food", "loading dock"]
            }
        }
    },
    {
        "sentence": "Whenever prop_1 holds, prop_2 holds as well.",
        "prop_dict": {
            "prop_1": {
                "action_canon": "idle",
                "action_ref": "remain still",
                "args_canon": [],
                "args_ref": []
            },
            "prop_2": {
                "action_canon": "get_help",
                "action_ref": "call for help",
                "args_canon": [],
                "args_ref": []
            }
        }
    },
    {
        "sentence": "If prop_2 holds, then in the next step prop_3 persists until prop_1 holds, or else prop_3 holds forever.",
        "prop_dict": {
            "prop_1": {
                "action_canon": "pickup",
                "action_ref": "grab",
                "args_canon": ["hot_dog"],
                "args_ref": ["bunned sausage"]
            },
            "prop_2": {
                "action_canon": "pickup",
                "action_ref": "grab",
                "args_canon": ["potted_plant"],
                "args_ref": ["plant"]
            },
            "prop_3": {
                "action_canon": "search",
                "action_ref": "search for",
                "args_canon": ["cup"],
                "args_ref": ["beverage cup"]
            }
        }
    },
]

SEARCH_AND_RESCUE_EXAMPLES = [
    {
        "sentence": "This controller must always avoid prop_1",
        "prop_dict": {
            "prop_1": {
                "action_canon": "record",
                "action_ref": "begin recording",
                "args_canon": ["fire_source"],
                "args_ref": ["fire source"]
            }
        }
    },
    {
        "sentence": "In this task, prop_1 then prop_2",
        "prop_dict": {
            "prop_1": {
                "action_canon": "photo",
                "action_ref": "take a photo of",
                "args_canon": ["flood"],
                "args_ref": ["flood"]
            },
            "prop_2": {
                "action_canon": "go_home",
                "action_ref": "return home",
                "args_canon": [],
                "args_ref": []
            }
        }
    },
    {
        "sentence": "If every prop_1 is eventually followed by prop_2 then prop_3 must occur infinitely often.",
        "prop_dict": {
            "prop_1": {
                "action_canon": "record",
                "action_ref": "record",
                "args_canon": ["flood"],
                "args_ref": ["flood"]
            },
            "prop_2": {
                "action_canon": "communicate",
                "action_ref": "talk to",
                "args_canon": ["safe_victim"],
                "args_ref": ["safe victim"]
            },
            "prop_3": {
                "action_canon": "avoid",
                "action_ref": "avoid",
                "args_canon": ["impending_debris"],
                "args_ref": ["impending debris"]
            }
        }
    },
]

TRAFFIC_LIGHT_EXAMPLES = [
    {
        "sentence": "You must eventually, avoid prop_1",
        "prop_dict": {
            "prop_1": {
                "action_canon": "change",
                "action_ref": "set",
                "args_canon": ["light_east", "yellow"],
                "args_ref": ["east light", "yellow"]
            }
        }
    },
    {
        "sentence": "Both prop_1 and prop_2 hold at every step.",
        "prop_dict": {
            "prop_1": {
                "action_canon": "change",
                "action_ref": "change",
                "args_canon": ["light_west", "red"],
                "args_ref": ["west light", "red"]
            },
            "prop_2": {
                "action_canon": "record",
                "action_ref": "take a video of",
                "args_canon": ["car", "southwest_10th_avenue"],
                "args_ref": ["car", "southwest 10th avenue"]
            }
        }
    },
    {
        "sentence": "If prop_1 holds, then in the next step prop_2 holds, and prop_3 holds in the step after that.",
        "prop_dict": {
            "prop_1": {
                "action_canon": "photo",
                "action_ref": "take a picture of",
                "args_canon": ["car", "northwest_6th_street"],
                "args_ref": ["car", "northwest 6th street"]
            },
            "prop_2": {
                "action_canon": "change",
                "action_ref": "set",
                "args_canon": ["light_east", "green"],
                "args_ref": ["east light", "green"]
            },
            "prop_3": {
                "action_canon": "get_help",
                "action_ref": "request assistance",
                "args_canon": [],
                "args_ref": []
            }
        }
    },
]

FEWSHOT_BY_SCENARIO = {
    "warehouse": WAREHOUSE_EXAMPLES,
    "search_and_rescue": SEARCH_AND_RESCUE_EXAMPLES,
    "traffic_light": TRAFFIC_LIGHT_EXAMPLES,
}

# ---------------------------------------------------------------------------
# System prompt (shared across all grounding experiments)
# ---------------------------------------------------------------------------

GROUNDING_SYSTEM = (
    "You are an LTL translation assistant, "
    "your goal is to return the desired prop_dict, a dictionary that relates "
    "natural language atomic proposition/predicate references to their "
    "canonical/known representation in the scenario."
)


def _format_example(ex: dict) -> str:
    """Format a single few-shot example for the prompt."""
    lines = [
        f"Sentence: {ex['sentence']}",
        f"Lifted: {ex['sentence']}",
        "Prop_dict:",
        json.dumps(ex["prop_dict"], indent=2),
    ]
    return "\n".join(lines)


def build_grounding_prompt_scenario(
    entry: dict,
    scenario_name: str,
    scenario_yaml_path: str,
) -> list:
    """
    Build the 'scenario' grounding prompt (Appendix A.6, second variant).
    Includes the full scenario YAML and 3 scenario-specific few-shot examples.
    """
    # Load scenario YAML block
    all_cfg = yaml.safe_load(Path(scenario_yaml_path).read_text())
    # Use a cleaned version without the new extensibility fields for the prompt
    # (matches what was shown in the paper's appendix A.8)
    cfg = all_cfg[scenario_name]
    scenario_block = yaml.dump({scenario_name: {
        "locations": cfg.get("locations", []),
        "actions": {k: {"role": v["role"], "params": v["params"]}
                    for k, v in cfg["actions"].items()},
        "targets": cfg.get("targets", {}),
    }}, default_flow_style=False)

    # Get scenario-specific few-shot examples
    examples = FEWSHOT_BY_SCENARIO.get(scenario_name, [])

    sentence = " ".join(entry["sentence"])
    lifted = " ".join(entry["lifted_sentence"])

    examples_text = "\n\n".join(_format_example(ex) for ex in examples)

    user_content = (
        f"Scenario Configuration:\n{scenario_block}\n"
        f"Few-shot Examples:\n{examples_text}\n\n"
        f"Now predict:\n"
        f"Sentence: {sentence}\n"
        f"Lifted: {lifted}\n"
        f"Prop_dict:"
    )

    return [
        {"role": "system", "content": GROUNDING_SYSTEM},
        {"role": "user", "content": user_content},
    ]


def build_grounding_prompt_fewshot(
    entry: dict,
    scenario_name: str,
) -> list:
    """
    Build the 'few-shot general' grounding prompt (Appendix A.6, first variant).
    Includes examples from ALL scenarios (9 total).
    """
    all_examples = []
    for name, exs in FEWSHOT_BY_SCENARIO.items():
        all_examples.extend(exs)

    sentence = " ".join(entry["sentence"])
    lifted = " ".join(entry["lifted_sentence"])

    examples_text = "\n\n".join(_format_example(ex) for ex in all_examples)

    user_content = (
        f"Few-shot Examples:\n{examples_text}\n\n"
        f"Now predict:\n"
        f"Sentence: {sentence}\n"
        f"Lifted: {lifted}\n"
        f"Prop_dict:"
    )

    return [
        {"role": "system", "content": GROUNDING_SYSTEM},
        {"role": "user", "content": user_content},
    ]
