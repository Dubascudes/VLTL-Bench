#!/usr/bin/env python3
"""Trace-sensitivity experiment for VLTL-Bench.

For each test entry, generates *N* diverse satisfying/violating trace
variants using Spot-based automata search and evaluates grounding
predictions against each variant.  Reports per-variant metrics and
their variance to quantify how sensitive evaluation is to trace choice.

Usage:
    python trace_sensitivity.py \
        --test-dir ../VLTL-Bench/test \
        --grounding-dir ../grounding_eval \
        --n-variants 5 \
        --output trace_sensitivity_results.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import buddy
import numpy as np
import spot

# --- Reuse evaluation helpers from end_to_end.py ---------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
from end_to_end import check_trace, load_grounding_predictions, ground_formula

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dataset_generators"))
from LTL_dataset_generator import _tokens_to_spot_formula


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_safe_formula(tokens: List[str]) -> str:
    """Convert grounded LTL tokens to parser-safe format (underscored atoms)."""
    safe_toks = []
    for tok in tokens:
        m = re.match(r"^(\w+)\(([^)]*)\)$", tok)
        if m:
            action = m.group(1)
            args = [a.strip() for a in m.group(2).split(",") if a.strip()]
            safe_toks.append("_".join([action] + args))
        else:
            safe_toks.append(tok)
    return " ".join(safe_toks)


def to_safe_trace(raw_trace: List[List[str]]) -> List[Set[str]]:
    safe_trace = []
    for step in raw_trace:
        safe_step = set()
        for ap in step:
            m = re.match(r"^(\w+)\(([^)]*)\)$", ap)
            if m:
                action = m.group(1)
                args = [a.strip() for a in m.group(2).split(",") if a.strip()]
                safe_step.add("_".join([action] + args))
            else:
                safe_step.add(ap)
        safe_trace.append(safe_step)
    return safe_trace


def indices_to_atoms(trace_idx: List[List[int]], atoms: List[str]) -> List[List[str]]:
    return [[atoms[i] for i in step] for step in trace_idx]


# ---------------------------------------------------------------------------
# Diverse trace generation via Spot
# ---------------------------------------------------------------------------

def _spot_diverse_traces(
    spot_formula: str,
    num_aps: int,
    n_traces: int = 5,
    trace_lens: Tuple[int, ...] = (3, 4, 5),
) -> List[List[List[int]]]:
    """Generate diverse finite traces accepted by the Büchi automaton.

    Returns traces as lists of AP-index lists (canonical p0-based ordering).
    """
    f = spot.formula(spot_formula)
    aut = spot.translate(f, "BA", "SBAcc")
    run = aut.accepting_run()
    if run is None:
        return []

    ap_names = [str(ap) for ap in aut.ap()]
    bd = aut.get_dict()
    ap_vars = [bd.varnum(ap) for ap in aut.ap()]
    aut_idx_to_canon = {i: int(name[1:]) for i, name in enumerate(ap_names)}

    def _bdd_to_random_indices(bdd_label):
        indices = []
        node = bdd_label
        for i in range(len(ap_names)):
            var = ap_vars[i]
            pos = buddy.bdd_restrict(node, buddy.bdd_ithvar(var))
            neg = buddy.bdd_restrict(node, buddy.bdd_nithvar(var))
            if pos == buddy.bddfalse:
                node = neg
            elif neg == buddy.bddfalse:
                indices.append(aut_idx_to_canon[i])
                node = pos
            else:
                if random.random() < 0.5:
                    indices.append(aut_idx_to_canon[i])
                    node = pos
                else:
                    node = neg
        return sorted(indices)

    seen = set()
    traces = []
    for _ in range(n_traces * 30):
        prefix = [_bdd_to_random_indices(step.label) for step in run.prefix]
        cycle = [_bdd_to_random_indices(step.label) for step in run.cycle]

        tl = random.choice(trace_lens)
        trace = list(prefix)
        if cycle:
            while len(trace) < tl:
                for cs in cycle:
                    trace.append(list(cs))
                    if len(trace) >= tl:
                        break
        trace = trace[:tl]

        key = str(trace)
        if key not in seen:
            seen.add(key)
            traces.append(trace)
            if len(traces) >= n_traces:
                break

    return traces


def generate_trace_variants(
    entry: Dict,
    n_variants: int = 5,
) -> Tuple[List[List[List[str]]], List[List[List[str]]]]:
    """Generate n_variants satisfying and n_variants violating traces.

    Each variant is verified under finite-trace semantics (matching
    the evaluation code in end_to_end.py).
    """
    tl_tokens = entry["tl"]
    spot_str, atoms = _tokens_to_spot_formula(tl_tokens)
    num_aps = len(atoms)
    safe_formula = _make_safe_formula(tl_tokens)

    def _generate_verified(formula_spot, should_satisfy):
        candidates = _spot_diverse_traces(
            formula_spot, num_aps,
            n_traces=n_variants * 5,
            trace_lens=(3, 4, 5),
        )
        verified = []
        for cand_idx in candidates:
            cand_atoms = indices_to_atoms(cand_idx, atoms)
            safe = to_safe_trace(cand_atoms)
            result = check_trace(safe_formula, safe)
            if result is not None and result == should_satisfy:
                verified.append(cand_atoms)
                if len(verified) >= n_variants:
                    break
        return verified

    good_variants = _generate_verified(spot_str, should_satisfy=True)
    neg_str = f"!({spot_str})"
    bad_variants = _generate_verified(neg_str, should_satisfy=False)

    return good_variants, bad_variants


# ---------------------------------------------------------------------------
# Sensitivity evaluation
# ---------------------------------------------------------------------------

def run_sensitivity_experiment(
    test_dir: Path,
    grounding_dir: Path,
    n_variants: int = 5,
    datasets: Tuple[str, ...] = ("search_and_rescue", "traffic_light", "warehouse"),
):
    """Run trace sensitivity experiment.

    Two evaluation modes:
    1. **Ground-truth formula** — uses gold grounded LTL directly to isolate
       trace sensitivity from grounding/translation errors.
    2. **Model grounding predictions** — substitutes predicted groundings,
       measuring real-world sensitivity.
    """
    results = {}

    for ds_name in datasets:
        test_path = test_dir / f"{ds_name}.jsonl"
        if not test_path.exists():
            print(f"  Skipping {ds_name}: {test_path} not found")
            continue

        with open(test_path) as f:
            test_entries = {e["id"]: e for e in (json.loads(l) for l in f)}

        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name}  ({len(test_entries)} entries)")
        print(f"{'='*60}")

        # Generate trace variants for all entries
        print(f"  Generating {n_variants} trace variants per entry...")
        entry_variants = {}
        n_good_generated = 0
        n_bad_generated = 0
        for eid, entry in test_entries.items():
            good_v, bad_v = generate_trace_variants(entry, n_variants)
            # Always include the original as variant 0
            good_v.insert(0, entry["good_trace"])
            bad_v.insert(0, entry["bad_trace"])
            entry_variants[eid] = (good_v, bad_v)
            n_good_generated += len(good_v) - 1
            n_bad_generated += len(bad_v) - 1

        avg_good = n_good_generated / len(test_entries)
        avg_bad = n_bad_generated / len(test_entries)
        print(f"  Generated avg {avg_good:.1f} good + {avg_bad:.1f} bad "
              f"variants per entry (target: {n_variants})")

        max_variants = max(
            max(len(gv), len(bv))
            for gv, bv in entry_variants.values()
        )

        # ---- Mode 1: Ground-truth formula (oracle) ----
        print(f"\n  --- Ground-truth formula (oracle) ---")
        gt_variant_metrics = []
        for vi in range(max_variants):
            ok_good = ok_bad = ok_both = total = 0
            for eid, entry in test_entries.items():
                safe_formula = _make_safe_formula(entry["tl"])

                good_vs, bad_vs = entry_variants[eid]
                gi = min(vi, len(good_vs) - 1)
                bi = min(vi, len(bad_vs) - 1)

                good_result = check_trace(safe_formula, to_safe_trace(good_vs[gi]))
                bad_result = check_trace(safe_formula, to_safe_trace(bad_vs[bi]))

                if good_result is None or bad_result is None:
                    total += 1
                    continue

                if good_result:
                    ok_good += 1
                if not bad_result:
                    ok_bad += 1
                if good_result and not bad_result:
                    ok_both += 1
                total += 1

            if total > 0:
                gt_variant_metrics.append((
                    100.0 * ok_good / total,
                    100.0 * ok_bad / total,
                    100.0 * ok_both / total,
                ))

        if gt_variant_metrics:
            _report("ground_truth", "oracle", ds_name, gt_variant_metrics, results)

        # ---- Mode 2: Model grounding predictions ----
        for model_path in sorted(grounding_dir.iterdir()):
            if not model_path.is_dir():
                continue
            model_name = model_path.name

            for prompt_type in ("base", "scenario"):
                preds = load_grounding_predictions(model_path, ds_name, prompt_type)
                if not preds:
                    continue

                print(f"\n  --- {model_name} ({prompt_type}) ---")

                variant_metrics = []
                for vi in range(max_variants):
                    ok_good = ok_bad = ok_both = total = 0

                    for eid, entry in test_entries.items():
                        if eid not in preds:
                            continue

                        pred_dict = preds[eid]
                        # Use the gold lifted formula (grounded_tl has prop_i tokens)
                        grounded_tl = entry.get("grounded_tl", entry.get("tl"))
                        if isinstance(grounded_tl, list):
                            grounded_tl = " ".join(grounded_tl)
                        masked_tokens = re.findall(r"\w+|[()]", grounded_tl)
                        grounded_str = ground_formula(
                            masked_tokens, pred_dict, entry["prop_dict"]
                        )
                        if grounded_str is None:
                            total += 1
                            continue

                        good_vs, bad_vs = entry_variants[eid]
                        gi = min(vi, len(good_vs) - 1)
                        bi = min(vi, len(bad_vs) - 1)

                        good_result = check_trace(grounded_str, to_safe_trace(good_vs[gi]))
                        bad_result = check_trace(grounded_str, to_safe_trace(bad_vs[bi]))

                        if good_result is None or bad_result is None:
                            total += 1
                            continue

                        if good_result:
                            ok_good += 1
                        if not bad_result:
                            ok_bad += 1
                        if good_result and not bad_result:
                            ok_both += 1
                        total += 1

                    if total > 0:
                        variant_metrics.append((
                            100.0 * ok_good / total,
                            100.0 * ok_bad / total,
                            100.0 * ok_both / total,
                        ))

                if variant_metrics:
                    _report(model_name, prompt_type, ds_name, variant_metrics, results)

    return results


def _report(model, prompt, ds_name, metrics, results):
    sats = [m[0] for m in metrics]
    unsats = [m[1] for m in metrics]
    boths = [m[2] for m in metrics]

    key = f"{model}/{prompt}/{ds_name}"
    results[key] = {
        "model": model,
        "prompt": prompt,
        "dataset": ds_name,
        "n_variants": len(metrics),
        "sat_acc":   {"mean": float(np.mean(sats)),   "std": float(np.std(sats)),   "min": float(min(sats)),   "max": float(max(sats)),   "values": [round(v, 1) for v in sats]},
        "unsat_acc": {"mean": float(np.mean(unsats)), "std": float(np.std(unsats)), "min": float(min(unsats)), "max": float(max(unsats)), "values": [round(v, 1) for v in unsats]},
        "both_acc":  {"mean": float(np.mean(boths)),  "std": float(np.std(boths)),  "min": float(min(boths)),  "max": float(max(boths)),  "values": [round(v, 1) for v in boths]},
    }

    print(f"    Sat:   {np.mean(sats):.1f}% +/- {np.std(sats):.1f}%  "
          f"(range {min(sats):.1f}--{max(sats):.1f}%)")
    print(f"    Unsat: {np.mean(unsats):.1f}% +/- {np.std(unsats):.1f}%  "
          f"(range {min(unsats):.1f}--{max(unsats):.1f}%)")
    print(f"    Both:  {np.mean(boths):.1f}% +/- {np.std(boths):.1f}%  "
          f"(range {min(boths):.1f}--{max(boths):.1f}%)")


def main():
    p = argparse.ArgumentParser(description="Trace sensitivity experiment")
    p.add_argument("--test-dir", type=Path,
                   default=Path(__file__).resolve().parent.parent / "VLTL-Bench" / "test")
    p.add_argument("--grounding-dir", type=Path,
                   default=Path(__file__).resolve().parent.parent / "grounding_eval")
    p.add_argument("--n-variants", type=int, default=5,
                   help="Number of diverse trace variants to generate per entry")
    p.add_argument("--output", type=Path, default=Path("trace_sensitivity_results.json"))
    p.add_argument("--datasets", nargs="+",
                   default=["search_and_rescue", "traffic_light", "warehouse"])
    args = p.parse_args()

    results = run_sensitivity_experiment(
        args.test_dir, args.grounding_dir, args.n_variants,
        tuple(args.datasets),
    )

    args.output.write_text(json.dumps(results, indent=2, default=float))
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
