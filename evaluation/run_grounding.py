#!/usr/bin/env python3
"""
Run grounding evaluation for a given model across all three VLTL-Bench datasets.

Usage:
    python run_grounding.py --model gpt-4o --prompt scenario --max-entries 500
    python run_grounding.py --model claude-sonnet --prompt fewshot
    python run_grounding.py --model llama-3.1-8b --prompt scenario
"""

import argparse
import json
import sys
from pathlib import Path
from tqdm import tqdm

from config import MODELS, DATASETS, TEST_DIR, SCENARIOS_YAML
from llm_client import call_llm
from prompts import build_grounding_prompt_scenario, build_grounding_prompt_fewshot

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_test_data(dataset_name: str, max_entries: int = None):
    """Load test entries from VLTL-Bench/test/."""
    path = REPO_ROOT / TEST_DIR / f"{dataset_name}.jsonl"
    entries = []
    with open(path) as f:
        for line in f:
            entries.append(json.loads(line))
            if max_entries and len(entries) >= max_entries:
                break
    return entries


def parse_response(raw: str) -> dict:
    """Parse the model's JSON response, stripping code fences if present."""
    clean = raw.strip()
    # Strip markdown code fences
    if clean.startswith("```"):
        lines = clean.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        clean = "\n".join(lines)
    # Strip "prop_dict:" prefix
    if clean.lstrip().startswith("prop_dict"):
        idx = clean.find("{")
        if idx >= 0:
            clean = clean[idx:]
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return None


def run_grounding(model_name: str, prompt_type: str, max_entries: int = None):
    """Run grounding evaluation and save results."""
    if model_name not in MODELS:
        print(f"Unknown model '{model_name}'. Available: {list(MODELS.keys())}")
        sys.exit(1)

    model_cfg = MODELS[model_name]
    safe_name = model_name.replace("/", "_").replace(".", "_")
    out_dir = REPO_ROOT / "grounding_eval" / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    yaml_path = str(REPO_ROOT / SCENARIOS_YAML)

    for ds_name in DATASETS:
        print(f"\n{'='*60}")
        print(f"  Model: {model_name}  |  Dataset: {ds_name}  |  Prompt: {prompt_type}")
        print(f"{'='*60}")

        entries = load_test_data(ds_name, max_entries)
        out_path = out_dir / f"{ds_name}_{prompt_type}.jsonl"

        # Resume from where we left off
        done_ids = set()
        if out_path.exists():
            with open(out_path) as f:
                for line in f:
                    r = json.loads(line)
                    done_ids.add(r["custom_id"])
            print(f"  Resuming: {len(done_ids)} already completed")

        with open(out_path, "a") as fout:
            for entry in tqdm(entries, desc=ds_name):
                custom_id = f"{ds_name}-{safe_name}-{entry['id']}"
                if custom_id in done_ids:
                    continue

                # Build prompt
                if prompt_type == "scenario":
                    messages = build_grounding_prompt_scenario(
                        entry, ds_name, yaml_path
                    )
                else:
                    messages = build_grounding_prompt_fewshot(entry, ds_name)

                # Call model
                try:
                    raw_response = call_llm(model_cfg, messages)
                except Exception as e:
                    print(f"  FAILED entry {entry['id']}: {e}")
                    raw_response = ""

                # Write result in same format as existing grounding_eval
                result = {
                    "custom_id": custom_id,
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": model_cfg["model_id"],
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": raw_response,
                                },
                            }],
                        },
                    },
                    "error": None,
                }
                fout.write(json.dumps(result) + "\n")
                fout.flush()

        print(f"  Results: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run VLTL-Bench grounding evaluation"
    )
    parser.add_argument(
        "-m", "--model", required=True,
        help=f"Model name from config. Available: {list(MODELS.keys())}",
    )
    parser.add_argument(
        "-p", "--prompt", default="scenario", choices=["scenario", "fewshot"],
        help="Prompt strategy (default: scenario)",
    )
    parser.add_argument(
        "-n", "--max-entries", type=int, default=None,
        help="Max entries per dataset (default: all)",
    )
    args = parser.parse_args()

    run_grounding(args.model, args.prompt, args.max_entries)


if __name__ == "__main__":
    main()
