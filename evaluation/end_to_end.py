#!/usr/bin/env python3
"""
End-to-end evaluation: grounding + translation + trace verification.

Takes grounding predictions from a model, substitutes them into the
best available translated formulas, and evaluates trace satisfaction.

This reproduces the paper's Table 6 (per-framework breakdown) and
Table 7 (best-of-each end-to-end) for new grounding models.

Usage:
    python end_to_end.py --grounding-model gpt-4o --grounding-prompt scenario
    python end_to_end.py --grounding-model claude-sonnet --grounding-prompt scenario
    python end_to_end.py   # evaluate all available grounding models
"""

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Set, Union

import pandas as pd
from tqdm import tqdm

from parse_utils import parse_grounding_response

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = REPO_ROOT / "VLTL-Bench" / "test"
GROUNDING_DIR = REPO_ROOT / "grounding_eval"
TRANSLATION_DIR = REPO_ROOT / "translation_eval"

DATASETS = ["search_and_rescue", "traffic_light", "warehouse"]

# ---------------------------------------------------------------------------
# LTL parsing and evaluation (from the paper's evaluation notebook)
# ---------------------------------------------------------------------------
try:
    from pyModelChecking.LTL import (
        Parser, AtomicProposition as AP, Not, And, Or, Imply, X, F, G, U
    )
    _PARSER = Parser()
    HAS_PYMC = True
except ImportError:
    HAS_PYMC = False
    print("WARNING: pyModelChecking not installed. Install with:")
    print("  pip install pyModelChecking")
    print("Trace verification will be skipped.\n")

TOKEN_MAP = {
    "globally": "G", "always": "G", "[]": "G",
    "finally": "F", "eventually": "F", "<>": "F",
    "next": "X", "until": "U",
    "not": "not", "!": "not",
    "&": "and", "|": "or", "or": "or",
    "imply": "-->", "implies": "-->", "->": "-->",
    "double_implies": "-->",
}
_AP_OK = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _normalise_tokens(tokens: List[str]) -> str:
    out = []
    for t in tokens:
        low = t.lower()
        if low in TOKEN_MAP:
            out.append(TOKEN_MAP[low])
        elif t in ("(", ")"):
            out.append(t)
        elif _AP_OK.match(t):
            out.append(t)
        else:
            out.append(f"'{t}'")
    return " ".join(out)


def _elim_impl_tokens(tokens: List[str]) -> List[str]:
    while True:
        depth = [0] * len(tokens)
        d = 0
        for i, tok in enumerate(tokens):
            if tok == "(":
                d += 1
            depth[i] = d
            if tok == ")":
                d -= 1
        for i, tok in enumerate(tokens):
            if tok not in ("->", "-->"):
                continue
            di = depth[i]
            j = i - 1
            while j >= 0 and depth[j] >= di:
                j -= 1
            lhs_start = j + 1
            k = i + 1
            while k < len(tokens) and depth[k] >= di:
                k += 1
            rhs_end = k
            lhs = tokens[lhs_start:i]
            rhs = tokens[i + 1:rhs_end]
            new = ["(", "(", "not"] + lhs + [")", "or", "("] + rhs + [")", ")"]
            tokens = tokens[:lhs_start] + new + tokens[rhs_end:]
            break
        else:
            return tokens


@lru_cache(maxsize=16384)
def _parse(formula_str: str):
    return _PARSER(formula_str)


def _eval(ast, trace: List[Set[str]], t: int = 0) -> bool:
    if isinstance(ast, AP):
        return str(ast) in trace[t]
    if isinstance(ast, Not):
        return not _eval(ast.subformula(0), trace, t)
    if isinstance(ast, And):
        return _eval(ast.subformula(0), trace, t) and _eval(ast.subformula(1), trace, t)
    if isinstance(ast, Or):
        return _eval(ast.subformula(0), trace, t) or _eval(ast.subformula(1), trace, t)
    if isinstance(ast, Imply):
        return (not _eval(ast.subformula(0), trace, t)) or _eval(ast.subformula(1), trace, t)
    if isinstance(ast, X):
        return _eval(ast.subformula(0), trace, min(t + 1, len(trace) - 1))
    if isinstance(ast, F):
        return any(_eval(ast.subformula(0), trace, k) for k in range(t, len(trace)))
    if isinstance(ast, G):
        return all(_eval(ast.subformula(0), trace, k) for k in range(t, len(trace)))
    if isinstance(ast, U):
        phi, psi = ast.subformula(0), ast.subformula(1)
        for k in range(t, len(trace)):
            if _eval(psi, trace, k):
                return all(_eval(phi, trace, j) for j in range(t, k))
        return False
    raise NotImplementedError(f"Unsupported AST node: {type(ast)}")


def _tokenise(phi: Union[List[str], str]) -> List[str]:
    if isinstance(phi, str):
        return re.findall(r"\w+|[()]", phi)
    return phi


def check_trace(formula_str: str, trace: List[Set[str]]) -> bool:
    """Parse an LTL formula and evaluate it on a trace. Returns None on parse error."""
    tokens = _tokenise(formula_str)
    norm = _normalise_tokens(tokens)
    toks = norm.split()
    elim = _elim_impl_tokens(toks)
    f_str = " ".join(elim)
    try:
        ast = _parse(f_str)
        return _eval(ast, trace)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Grounding result loading
# ---------------------------------------------------------------------------

def load_grounding_predictions(model_dir: Path, ds_name: str, prompt_type: str) -> Dict:
    """Load grounding predictions as {entry_id: pred_prop_dict}."""
    path = model_dir / f"{ds_name}_{prompt_type}.jsonl"
    if not path.exists():
        return {}

    preds = {}
    for line in open(path):
        resp = json.loads(line)
        entry_id = int(resp["custom_id"].split("-")[-1])
        raw = resp["response"]["body"]["choices"][0]["message"]["content"]
        preds[entry_id] = parse_grounding_response(raw)

    return preds


# ---------------------------------------------------------------------------
# Translation result loading
# ---------------------------------------------------------------------------

def find_best_translation(ds_name: str) -> Dict:
    """
    Load the best available translated formulas for a dataset.

    The paper's Table 7 uses the best lifting + translation combo.
    We use gt_masked_nl (ground-truth lifting) with gpt-4.1-mini
    as the translation model, which is the top performer in Table 4.
    """
    # Try multiple translation sources in order of quality.
    # All use lifted (prop_i) formulas so grounding substitution works.
    # The paper's Table 4 shows NL2TL t5-base with gt_lifting is best (100%),
    # followed by nl2spec with gpt-4.1-mini.
    candidates = [
        TRANSLATION_DIR / "nl2tl" / "t5_base" / "gt_lifting" / f"{ds_name}.jsonl",
        TRANSLATION_DIR / "nl2tl" / "gt_lifting" / f"{ds_name}.jsonl",
        TRANSLATION_DIR / "nl2spec" / "gt_masked_nl" / f"nl2spec_gpt-4.1-mini" / f"{ds_name}.jsonl",
        TRANSLATION_DIR / "nl2ltl" / "gt_masked_nl" / f"nl2ltl_gpt-4.1-mini" / f"{ds_name}.jsonl",
        TRANSLATION_DIR / "nl2ltl" / "gt_masked_nl" / f"nl2ltl_gpt-4o-mini" / f"{ds_name}.jsonl",
    ]

    for path in candidates:
        if path.exists():
            results = {}
            for line in open(path):
                e = json.loads(line)
                results[e["id"]] = e
            if results:
                print(f"    Using translations from: {path.relative_to(REPO_ROOT)}")
                return results

    return {}


# ---------------------------------------------------------------------------
# End-to-end assembly and evaluation
# ---------------------------------------------------------------------------

def ground_formula(masked_tl: List[str], pred_dict: Dict, gold_dict: Dict) -> str:
    """
    Substitute grounding predictions into a masked (lifted) formula.

    masked_tl has tokens like "prop_1", "prop_2" etc.
    pred_dict maps "prop_1" -> {"action_canon": ..., "args_canon": [...]}

    Returns the grounded formula string with safe atom identifiers
    (underscored, no parens/commas) that the LTL parser can handle,
    or None if grounding failed.
    """
    grounded_tokens = []
    for tok in masked_tl:
        if tok.startswith("prop_") and tok in gold_dict:
            pred_prop = pred_dict.get(tok) if pred_dict else None
            if pred_prop is None:
                return None

            action = pred_prop.get("action_canon", "")
            args = pred_prop.get("args_canon", [])
            # Build a parser-safe atom: "deliver_zebra_shelf" instead of "deliver(zebra,shelf)"
            parts = [action] + list(args)
            atom = "_".join(str(p) for p in parts)
            grounded_tokens.append(atom)
        else:
            grounded_tokens.append(tok)

    return " ".join(grounded_tokens)


def run_end_to_end(grounding_model: str, grounding_prompt: str):
    """Run end-to-end evaluation for one grounding model."""

    model_dir = GROUNDING_DIR / grounding_model
    if not model_dir.exists():
        print(f"No grounding results found at {model_dir}")
        return []

    records = []

    for ds_name in DATASETS:
        print(f"\n  Dataset: {ds_name}")

        # Load components
        grounding_preds = load_grounding_predictions(model_dir, ds_name, grounding_prompt)
        if not grounding_preds:
            print(f"    No grounding predictions found for {ds_name}_{grounding_prompt}")
            continue

        translations = find_best_translation(ds_name)
        if not translations:
            print(f"    No translation results found for {ds_name}")
            continue

        # Load gold test data
        test_entries = {}
        with open(TEST_DIR / f"{ds_name}.jsonl") as f:
            for line in f:
                e = json.loads(line)
                test_entries[e["id"]] = e

        total = 0
        ok_good = 0
        ok_bad = 0
        ok_both = 0
        ground_fail = 0
        parse_fail = 0

        # Evaluate each entry that has both grounding + translation
        common_ids = set(grounding_preds.keys()) & set(translations.keys())
        for eid in sorted(common_ids):
            gt = test_entries.get(eid)
            if gt is None:
                continue

            pred_dict = grounding_preds[eid]
            trans = translations[eid]

            # Get the translated formula (lifted, with prop_i placeholders)
            phi_masked = trans.get("prediction", "")
            if isinstance(phi_masked, list):
                phi_masked = " ".join(phi_masked)

            # Clean prediction prefixes
            if phi_masked.startswith("LTL:"):
                phi_masked = phi_masked[4:]
            for suffix in ("*FINISH*", "FINISH"):
                if phi_masked.endswith(suffix):
                    phi_masked = phi_masked[:-len(suffix)]

            # Ground the formula using predictions
            masked_tokens = _tokenise(phi_masked)
            grounded_str = ground_formula(masked_tokens, pred_dict, gt["prop_dict"])

            if grounded_str is None:
                ground_fail += 1
                total += 1
                continue

            if not HAS_PYMC:
                total += 1
                continue

            # Build traces with parser-safe atom labels (matching grounded formula format)
            def atom_to_safe(action, args):
                parts = [action] + list(args)
                return "_".join(str(p) for p in parts)

            # Map "deliver(zebra,shelf)" -> "deliver_zebra_shelf" for trace labels
            def to_safe_trace(raw_trace):
                safe_trace = []
                for step in raw_trace:
                    safe_step = set()
                    for ap in step:
                        # Parse "action(arg1,arg2)" format
                        m = re.match(r"^(\w+)\(([^)]*)\)$", ap)
                        if m:
                            action = m.group(1)
                            args = [a.strip() for a in m.group(2).split(",") if a.strip()]
                            safe_step.add(atom_to_safe(action, args))
                        else:
                            safe_step.add(ap)
                    safe_trace.append(safe_step)
                return safe_trace

            good_trace = to_safe_trace(gt["good_trace"])
            bad_trace = to_safe_trace(gt["bad_trace"])

            # Evaluate
            good_result = check_trace(grounded_str, good_trace)
            bad_result = check_trace(grounded_str, bad_trace)

            if good_result is None or bad_result is None:
                parse_fail += 1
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
            records.append({
                "grounding_model": grounding_model,
                "grounding_prompt": grounding_prompt,
                "dataset": ds_name,
                "total": total,
                "sat_acc": round(100.0 * ok_good / total, 1),
                "unsat_acc": round(100.0 * ok_bad / total, 1),
                "both_acc": round(100.0 * ok_both / total, 1),
                "ground_fail": ground_fail,
                "parse_fail": parse_fail,
            })

            print(f"    n={total}  Sat={ok_good}/{total}({records[-1]['sat_acc']}%)  "
                  f"Unsat={ok_bad}/{total}({records[-1]['unsat_acc']}%)  "
                  f"Both={ok_both}/{total}({records[-1]['both_acc']}%)  "
                  f"(grounding_fail={ground_fail}, parse_fail={parse_fail})")

    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="End-to-end VLTL-Bench evaluation (grounding + translation + verification)"
    )
    parser.add_argument(
        "-m", "--grounding-model", default=None,
        help="Specific grounding model directory name (default: all)",
    )
    parser.add_argument(
        "-p", "--grounding-prompt", default="scenario",
        choices=["scenario", "fewshot", "base"],
    )
    args = parser.parse_args()

    if args.grounding_model:
        model_dirs = [args.grounding_model]
    else:
        model_dirs = sorted(
            d.name for d in GROUNDING_DIR.iterdir() if d.is_dir()
        )

    all_records = []
    for model_name in model_dirs:
        print(f"\n{'='*60}")
        print(f"  Grounding model: {model_name}  |  Prompt: {args.grounding_prompt}")
        print(f"{'='*60}")
        records = run_end_to_end(model_name, args.grounding_prompt)
        all_records.extend(records)

    if not all_records:
        print("\nNo results to report.")
        return

    df = pd.DataFrame(all_records)

    # Table 7 format: end-to-end accuracy (both_acc) per model x dataset
    print(f"\n\n{'='*60}")
    print("  End-to-End Accuracy (%) — Table 7 format")
    print(f"{'='*60}")
    pivot = df.pivot_table(
        index=["grounding_model", "grounding_prompt"],
        columns="dataset",
        values="both_acc",
        aggfunc="first",
    )
    print(pivot.to_string())

    # Table 6 format: sat/unsat/both breakdown
    print(f"\n\n{'='*60}")
    print("  Trace Evaluation Breakdown (%) — Table 6 format")
    print(f"{'='*60}")
    for _, row in df.iterrows():
        print(f"  {row['grounding_model']:20s} {row['dataset']:25s}  "
              f"Sat={row['sat_acc']:5.1f}  Unsat={row['unsat_acc']:5.1f}  Both={row['both_acc']:5.1f}")


if __name__ == "__main__":
    main()
