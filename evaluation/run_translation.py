#!/usr/bin/env python3
"""
Run lifted NL -> lifted LTL translation evaluation for a given model.

Generates batch input files and/or runs synchronously, matching
the paper's Table 4 evaluation (TransAcc on lifted NL).

Usage:
    python run_translation.py --model gpt-5 --generate-batch
    python run_translation.py --model gpt-5 --run-sync --max-entries 50
"""

import argparse
import json
import sys
from pathlib import Path
from tqdm import tqdm

from config import MODELS, DATASETS, TEST_DIR
from prompts_translation import build_translation_prompt
from llm_client import call_llm
from parse_utils import build_openai_batch_body, build_anthropic_batch_params

REPO_ROOT = Path(__file__).resolve().parent.parent
N_ENTRIES = 500  # Match existing experiments


def load_entries(ds_name: str):
    path = REPO_ROOT / TEST_DIR / f"{ds_name}.jsonl"
    entries = []
    with open(path) as f:
        for line in f:
            entries.append(json.loads(line))
            if len(entries) >= N_ENTRIES:
                break
    return entries


def generate_openai_batch(model_name: str, model_cfg: dict):
    """Generate OpenAI batch input JSONL for translation."""
    safe_name = model_name.replace("/", "_").replace(".", "_")
    out_dir = REPO_ROOT / "batch_inputs" / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for ds_name in DATASETS:
        entries = load_entries(ds_name)
        out_path = out_dir / f"{ds_name}_translation.jsonl"

        with open(out_path, "w") as fout:
            for entry in entries:
                custom_id = f"{ds_name}-{safe_name}-translation-{entry['id']}"
                messages = build_translation_prompt(entry)

                batch_req = {
                    "custom_id": custom_id,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": build_openai_batch_body(model_cfg, messages),
                }
                fout.write(json.dumps(batch_req) + "\n")

        print(f"  {ds_name}: {len(entries)} requests -> {out_path}")


def generate_anthropic_batch(model_name: str, model_cfg: dict):
    """Generate Anthropic batch input JSONL for translation."""
    safe_name = model_name.replace("/", "_").replace(".", "_")
    out_dir = REPO_ROOT / "batch_inputs" / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for ds_name in DATASETS:
        entries = load_entries(ds_name)
        out_path = out_dir / f"{ds_name}_translation.jsonl"

        with open(out_path, "w") as fout:
            for entry in entries:
                custom_id = f"{ds_name}-{safe_name}-translation-{entry['id']}"
                messages = build_translation_prompt(entry)

                system_text = ""
                user_messages = []
                for m in messages:
                    if m["role"] == "system":
                        system_text = m["content"]
                    else:
                        user_messages.append(m)

                batch_req = {
                    "custom_id": custom_id,
                    "params": build_anthropic_batch_params(model_cfg, system_text, user_messages),
                }
                fout.write(json.dumps(batch_req) + "\n")

        print(f"  {ds_name}: {len(entries)} requests -> {out_path}")


def run_sync(model_name: str, model_cfg: dict, max_entries: int = None):
    """Run translation synchronously and save results."""
    safe_name = model_name.replace("/", "_").replace(".", "_")
    out_dir = REPO_ROOT / "translation_eval" / "llm_direct" / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    n = max_entries or N_ENTRIES

    for ds_name in DATASETS:
        print(f"\n  [{ds_name}] Running translation ({model_name})...")
        entries = load_entries(ds_name)[:n]
        out_path = out_dir / f"{ds_name}.jsonl"

        done_ids = set()
        if out_path.exists():
            with open(out_path) as f:
                for line in f:
                    done_ids.add(json.loads(line)["id"])
            print(f"    Resuming: {len(done_ids)} already done")

        with open(out_path, "a") as fout:
            for entry in tqdm(entries, desc=ds_name):
                if entry["id"] in done_ids:
                    continue

                messages = build_translation_prompt(entry)
                try:
                    prediction = call_llm(model_cfg, messages)
                except Exception as e:
                    print(f"    FAILED {entry['id']}: {e}")
                    prediction = ""

                # Clean prediction
                prediction = prediction.strip()
                if prediction.startswith("LTL:"):
                    prediction = prediction[4:].strip()
                # Strip code fences
                if prediction.startswith("```"):
                    lines = prediction.splitlines()
                    lines = lines[1:]
                    if lines and lines[-1].strip().startswith("```"):
                        lines = lines[:-1]
                    prediction = "\n".join(lines).strip()

                result = dict(entry)
                result["prediction"] = prediction
                fout.write(json.dumps(result) + "\n")
                fout.flush()

        print(f"    Results: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run VLTL-Bench translation evaluation (lifted NL -> lifted LTL)"
    )
    parser.add_argument(
        "-m", "--model", required=True,
        help=f"Model name. Available: {list(MODELS.keys())}",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--generate-batch", action="store_true",
        help="Generate batch input files (for OpenAI/Anthropic batch API)",
    )
    group.add_argument(
        "--run-sync", action="store_true",
        help="Run synchronously (one request at a time)",
    )
    parser.add_argument(
        "-n", "--max-entries", type=int, default=None,
        help="Max entries per dataset for sync mode (default: 500)",
    )
    args = parser.parse_args()

    if args.model not in MODELS:
        print(f"Unknown model '{args.model}'. Available: {list(MODELS.keys())}")
        sys.exit(1)

    model_cfg = MODELS[args.model]

    if args.generate_batch:
        provider = model_cfg["provider"]
        print(f"Generating {provider} translation batch inputs for {args.model}")
        if provider == "openai":
            generate_openai_batch(args.model, model_cfg)
        elif provider == "anthropic":
            generate_anthropic_batch(args.model, model_cfg)
        else:
            print(f"Batch mode not supported for provider '{provider}'. Use --run-sync.")
            sys.exit(1)
        print(f"\nSubmit with: python submit_translation_batches.py --model {args.model}")
    else:
        run_sync(args.model, model_cfg, args.max_entries)


if __name__ == "__main__":
    main()
