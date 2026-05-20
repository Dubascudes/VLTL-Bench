#!/usr/bin/env python3
"""
Compute grounding accuracy metrics from evaluation results.

Matches the paper's Section 3.3 metrics:
  - Per-AP accuracy:  fraction of correctly grounded atomic propositions
  - Per-AP-dictionary accuracy: fraction of entries where ALL APs are correct

Usage:
    python compute_metrics.py                          # all models, all datasets
    python compute_metrics.py --model gpt-4o           # specific model
    python compute_metrics.py --model claude-sonnet --dataset warehouse
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from parse_utils import parse_grounding_response

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "grounding_eval"
TEST_DIR = REPO_ROOT / "VLTL-Bench" / "test"


def load_ground_truth():
    """Load gold prop_dicts from test set, keyed by (dataset, entry_id)."""
    gt = {}
    for ds_file in TEST_DIR.glob("*.jsonl"):
        ds_name = ds_file.stem
        with open(ds_file) as f:
            for line in f:
                entry = json.loads(line)
                gt[(ds_name, entry["id"])] = entry["prop_dict"]
    return gt


def prop_matches(pred_prop: dict, gold_prop: dict) -> bool:
    """Check if a single predicted proposition matches the gold."""
    if pred_prop is None or gold_prop is None:
        return False
    return (
        pred_prop.get("action_canon") == gold_prop.get("action_canon")
        and pred_prop.get("args_canon") == gold_prop.get("args_canon")
    )


def compute_grounding_metrics(model_dir: Path, gt: dict):
    """Compute metrics for all result files in a model directory."""
    records = []

    for result_file in sorted(model_dir.glob("*.jsonl")):
        stem = result_file.stem  # e.g. "warehouse_scenario"
        parts = stem.rsplit("_", 1)
        if len(parts) != 2:
            continue
        dataset, prompt_type = parts

        total_aps = 0
        correct_aps = 0
        total_dicts = 0
        correct_dicts = 0
        parse_errors = 0

        with open(result_file) as f:
            for line in f:
                resp = json.loads(line)
                cid = resp["custom_id"]
                entry_id = int(cid.split("-")[-1])

                raw = resp["response"]["body"]["choices"][0]["message"]["content"]
                pred_dict = parse_grounding_response(raw)

                gold_dict = gt.get((dataset, entry_id))
                if gold_dict is None:
                    continue

                total_dicts += 1

                if pred_dict is None:
                    parse_errors += 1
                    total_aps += len(gold_dict)
                    continue

                all_correct = True
                for prop_key, gold_prop in gold_dict.items():
                    total_aps += 1
                    pred_prop = pred_dict.get(prop_key)
                    if prop_matches(pred_prop, gold_prop):
                        correct_aps += 1
                    else:
                        all_correct = False

                if all_correct:
                    correct_dicts += 1

        ap_acc = 100.0 * correct_aps / total_aps if total_aps > 0 else 0.0
        dict_acc = 100.0 * correct_dicts / total_dicts if total_dicts > 0 else 0.0

        records.append({
            "model": model_dir.name,
            "dataset": dataset,
            "prompt": prompt_type,
            "per_ap_acc": round(ap_acc, 1),
            "per_dict_acc": round(dict_acc, 1),
            "total_entries": total_dicts,
            "parse_errors": parse_errors,
        })

    return records


def main():
    parser = argparse.ArgumentParser(description="Compute VLTL-Bench grounding metrics")
    parser.add_argument("-m", "--model", default=None, help="Specific model dir to evaluate")
    parser.add_argument("-d", "--dataset", default=None, help="Specific dataset to filter")
    args = parser.parse_args()

    gt = load_ground_truth()
    all_records = []

    if args.model:
        model_dirs = [RESULTS_DIR / args.model]
    else:
        model_dirs = sorted(d for d in RESULTS_DIR.iterdir() if d.is_dir())

    for model_dir in model_dirs:
        if not model_dir.is_dir():
            continue
        records = compute_grounding_metrics(model_dir, gt)
        all_records.extend(records)

    if not all_records:
        print("No results found.")
        return

    df = pd.DataFrame(all_records)
    if args.dataset:
        df = df[df["dataset"] == args.dataset]

    # Print per-AP accuracy table (matches Table 5 format)
    print("\n=== Per-AP Accuracy (%) ===")
    ap_pivot = df.pivot_table(
        index=["model", "prompt"], columns="dataset",
        values="per_ap_acc", aggfunc="first"
    )
    print(ap_pivot.to_string())

    print("\n=== Per-AP-Dictionary Accuracy (%) ===")
    dict_pivot = df.pivot_table(
        index=["model", "prompt"], columns="dataset",
        values="per_dict_acc", aggfunc="first"
    )
    print(dict_pivot.to_string())

    print("\n=== Parse Errors ===")
    err_pivot = df.pivot_table(
        index=["model", "prompt"], columns="dataset",
        values="parse_errors", aggfunc="first"
    )
    print(err_pivot.to_string())


if __name__ == "__main__":
    main()
