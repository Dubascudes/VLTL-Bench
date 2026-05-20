"""
Prompt builder for direct NL -> grounded LTL translation (no intermediate steps).

The model receives a raw natural language specification and the scenario config,
and must output the fully grounded LTL formula in a single step.
"""

import yaml
from pathlib import Path


DIRECT_SYSTEM = (
    "You are an expert in Linear Temporal Logic (LTL). "
    "Given a natural language specification and a scenario configuration, "
    "translate the specification directly into a fully grounded LTL formula.\n\n"
    "Use these LTL operators: globally, finally, next, until, implies, "
    "double_implies, and, or, not\n\n"
    "Ground each action using the canonical action names and arguments from the "
    "scenario configuration. Format grounded atoms as: action(arg1,arg2) or just "
    "action for zero-argument actions.\n\n"
    "Respond with ONLY the grounded LTL formula, nothing else."
)


# Few-shot examples: raw NL -> grounded LTL (3 per scenario)
DIRECT_EXAMPLES = {
    "warehouse": [
        {
            "nl": "The system must eventually, avoid drop off the square food to the loading dock.",
            "ltl": "finally ( not deliver(sandwich,loading_dock) )",
        },
        {
            "nl": "Whenever remain still holds, call for help holds as well.",
            "ltl": "globally ( idle implies get_help )",
        },
        {
            "nl": "If grab the plant holds, then in the next step search for the beverage cup persists until grabing the bunned sausage holds, or else search for the beverage cup holds forever.",
            "ltl": "pickup(potted_plant) implies next ( ( search(cup) until pickup(hot_dog) ) or globally search(cup) )",
        },
    ],
    "search_and_rescue": [
        {
            "nl": "This controller must always avoid begin recording fire source.",
            "ltl": "globally ( not record(fire_source) )",
        },
        {
            "nl": "In this task, take a photo of flood, then return home.",
            "ltl": "finally ( photo(flood) and next go_home )",
        },
        {
            "nl": "If every record flood is eventually followed by talking to the safe victim, then avoid the impending debris must occur infinitely often.",
            "ltl": "globally ( record(flood) implies finally communicate(safe_victim) ) implies globally finally avoid(impending_debris)",
        },
    ],
    "traffic_light": [
        {
            "nl": "You must eventually, avoid set east light yellow.",
            "ltl": "finally ( not change(light_east,yellow) )",
        },
        {
            "nl": "Both change west light red and take a video of the car on southwest 10th avenue hold at every step.",
            "ltl": "globally ( change(light_west,red) and record(car,southwest_10th_avenue) )",
        },
        {
            "nl": "If take a picture of the car on northwest 6th street holds, and set east light green holds next, then request assistance holds in the step after that.",
            "ltl": "globally ( photo(car,northwest_6th_street) and next change(light_east,green) implies next next get_help )",
        },
    ],
}


def build_direct_translation_prompt(
    entry: dict,
    scenario_name: str,
    scenario_yaml_path: str,
) -> list:
    """
    Build a prompt for direct NL -> grounded LTL translation.
    Includes scenario config and 3 scenario-specific few-shot examples.
    """
    all_cfg = yaml.safe_load(Path(scenario_yaml_path).read_text())
    cfg = all_cfg[scenario_name]
    scenario_block = yaml.dump({scenario_name: {
        "locations": cfg.get("locations", []),
        "actions": {k: {"role": v["role"], "params": v["params"]}
                    for k, v in cfg["actions"].items()},
        "targets": cfg.get("targets", {}),
    }}, default_flow_style=False)

    examples = DIRECT_EXAMPLES.get(scenario_name, [])
    examples_text = "\n".join(
        f"NL: {ex['nl']}\nLTL: {ex['ltl']}" for ex in examples
    )

    sentence = " ".join(entry["sentence"])

    user_content = (
        f"Scenario Configuration:\n{scenario_block}\n"
        f"Examples:\n{examples_text}\n\n"
        f"NL: {sentence}\n"
        f"LTL:"
    )

    return [
        {"role": "system", "content": DIRECT_SYSTEM},
        {"role": "user", "content": user_content},
    ]
