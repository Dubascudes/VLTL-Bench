#!/usr/bin/env python3
"""
Compute metrics for direct NL -> grounded LTL translation results.

Reports:
  - Exact match accuracy (prediction == gold grounded LTL)
  - Trace evaluation accuracy (sat/unsat/both) using pyModelChecking

Usage:
    python compute_direct_metrics.py                    # all models
    python compute_direct_metrics.py --model gpt-5
"""

import argparse
import json
import re
import difflib
from pathlib import Path
from typing import List, Set

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DIRECT_DIR = REPO_ROOT / "translation_eval" / "direct"
TEST_DIR = REPO_ROOT / "VLTL-Bench" / "test"
DATASETS = ["search_and_rescue", "traffic_light", "warehouse"]

# Import trace checking from end_to_end
try:
    from end_to_end import check_trace, HAS_PYMC
except ImportError:
    HAS_PYMC = False


def _safe_atom(ap: str) -> str:
    """Convert 'action(arg1,arg2)' to 'action_arg1_arg2' for parser safety."""
    m = re.match(r"^(\w+)\(([^)]*)\)$", ap)
    if m:
        action = m.group(1)
        args = [a.strip() for a in m.group(2).split(",") if a.strip()]
        return "_".join([action] + args)
    return ap


def _safe_formula(formula_tokens: List[str]) -> str:
    """Replace function-call atoms with parser-safe identifiers in a formula string."""
    text = " ".join(formula_tokens) if isinstance(formula_tokens, list) else formula_tokens
    # Replace action(arg1,arg2) patterns
    def repl(m):
        action = m.group(1)
        args = [a.strip() for a in m.group(2).split(",") if a.strip()]
        return "_".join([action] + args)
    return re.sub(r"(\w+)\(([^)]*)\)", repl, text)


def _safe_trace(raw_trace):
    return [{_safe_atom(ap) for ap in step} for step in raw_trace]


def compute_metrics(model_dir: Path):
    records = []

    for ds_name in DATASETS:
        path = model_dir / f"{ds_name}.jsonl"
        if not path.exists():
            continue

        total = 0
        exact_match = 0
        sim_total = 0.0
        ok_good = 0
        ok_bad = 0
        ok_both = 0
        parse_fail = 0

        for line in open(path):
            entry = json.loads(line)
            pred = entry.get("prediction", "").strip()
            gold = " ".join(entry.get("tl", []))

            total += 1

            # Exact match (normalize whitespace)
            pred_norm = " ".join(pred.split())
            gold_norm = " ".join(gold.split())
            if pred_norm == gold_norm:
                exact_match += 1

            # Sequence similarity
            sim_total += difflib.SequenceMatcher(None, pred_norm, gold_norm).ratio()

            # Trace verification
            if HAS_PYMC:
                safe_pred = _safe_formula(pred)
                good_trace = _safe_trace(entry.get("good_trace", []))
                bad_trace = _safe_trace(entry.get("bad_trace", []))

                if not good_trace or not bad_trace:
                    continue

                good_result = check_trace(safe_pred, good_trace)
                bad_result = check_trace(safe_pred, bad_trace)

                if good_result is None or bad_result is None:
                    parse_fail += 1
                    continue

                if good_result:
                    ok_good += 1
                if not bad_result:
                    ok_bad += 1
                if good_result and not bad_result:
                    ok_both += 1

        if total == 0:
            continue

        record = {
            "model": model_dir.name,
            "dataset": ds_name,
            "total": total,
            "exact_match": round(100.0 * exact_match / total, 1),
            "avg_similarity": round(100.0 * sim_total / total, 1),
        }
        if HAS_PYMC:
            record.update({
                "sat_acc": round(100.0 * ok_good / total, 1),
                "unsat_acc": round(100.0 * ok_bad / total, 1),
                "both_acc": round(100.0 * ok_both / total, 1),
                "parse_fail": parse_fail,
            })
        records.append(record)

        print(f"  {model_dir.name:20s} {ds_name:25s} "
              f"exact={record['exact_match']:5.1f}%  sim={record['avg_similarity']:5.1f}%"
              + (f"  sat={record.get('sat_acc',0):5.1f}%  unsat={record.get('unsat_acc',0):5.1f}%  "
                 f"both={record.get('both_acc',0):5.1f}%  (parse_err={record.get('parse_fail',0)})"
                 if HAS_PYMC else ""))

    return records


def main():
    parser = argparse.ArgumentParser(
        description="Compute metrics for direct NL -> grounded LTL translation"
    )
    parser.add_argument("-m", "--model", default=None)
    args = parser.parse_args()

    if args.model:
        model_dirs = [DIRECT_DIR / args.model]
    else:
        model_dirs = sorted(d for d in DIRECT_DIR.iterdir() if d.is_dir()) if DIRECT_DIR.exists() else []

    if not model_dirs:
        print("No direct translation results found.")
        return

    all_records = []
    for d in model_dirs:
        if d.is_dir():
            all_records.extend(compute_metrics(d))

    if not all_records:
        print("No results.")
        return

    df = pd.DataFrame(all_records)

    print(f"\n{'='*60}")
    print("  Direct Translation — Exact Match (%)")
    print(f"{'='*60}")
    pivot = df.pivot_table(index="model", columns="dataset", values="exact_match", aggfunc="first")
    print(pivot.to_string())

    if HAS_PYMC and "both_acc" in df.columns:
        print(f"\n{'='*60}")
        print("  Direct Translation — Trace Eval Both (%)")
        print(f"{'='*60}")
        pivot2 = df.pivot_table(index="model", columns="dataset", values="both_acc", aggfunc="first")
        print(pivot2.to_string())


if __name__ == "__main__":
    main()
