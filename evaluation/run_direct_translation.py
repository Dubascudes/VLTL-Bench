#!/usr/bin/env python3
"""
Run direct NL -> grounded LTL translation (no lifting/grounding/translation split).

This addresses TPoj's question: "what if we were to ask GPT 5.2 to directly
do the translation instead of all these intermediate steps, how well would it do?"

Generates batch inputs or runs synchronously. Results are evaluated against
the gold grounded LTL using both exact match and trace verification.

Usage:
    python run_direct_translation.py --model gpt-5 --generate-batch
    python run_direct_translation.py --model gpt-5 --run-sync --max-entries 50
"""

import argparse
import json
import sys
from pathlib import Path
from tqdm import tqdm

from config import MODELS, DATASETS, TEST_DIR, SCENARIOS_YAML
from prompts_direct import build_direct_translation_prompt
from llm_client import call_llm
from parse_utils import build_openai_batch_body, build_anthropic_batch_params

REPO_ROOT = Path(__file__).resolve().parent.parent
N_ENTRIES = 500


def load_entries(ds_name: str):
    path = REPO_ROOT / TEST_DIR / f"{ds_name}.jsonl"
    entries = []
    with open(path) as f:
        for line in f:
            entries.append(json.loads(line))
            if len(entries) >= N_ENTRIES:
                break
    return entries


def clean_prediction(raw: str) -> str:
    """Strip common LLM output artifacts."""
    pred = raw.strip()
    if pred.startswith("LTL:"):
        pred = pred[4:].strip()
    if pred.startswith("```"):
        lines = pred.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        pred = "\n".join(lines).strip()
    return pred


def generate_openai_batch(model_name: str, model_cfg: dict):
    safe_name = model_name.replace("/", "_").replace(".", "_")
    out_dir = REPO_ROOT / "batch_inputs" / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = str(REPO_ROOT / SCENARIOS_YAML)

    for ds_name in DATASETS:
        entries = load_entries(ds_name)
        out_path = out_dir / f"{ds_name}_direct.jsonl"

        with open(out_path, "w") as fout:
            for entry in entries:
                custom_id = f"{ds_name}-{safe_name}-direct-{entry['id']}"
                messages = build_direct_translation_prompt(entry, ds_name, yaml_path)
                batch_req = {
                    "custom_id": custom_id,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": build_openai_batch_body(model_cfg, messages),
                }
                fout.write(json.dumps(batch_req) + "\n")

        print(f"  {ds_name}: {len(entries)} requests -> {out_path}")


def generate_anthropic_batch(model_name: str, model_cfg: dict):
    safe_name = model_name.replace("/", "_").replace(".", "_")
    out_dir = REPO_ROOT / "batch_inputs" / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = str(REPO_ROOT / SCENARIOS_YAML)

    for ds_name in DATASETS:
        entries = load_entries(ds_name)
        out_path = out_dir / f"{ds_name}_direct.jsonl"

        with open(out_path, "w") as fout:
            for entry in entries:
                custom_id = f"{ds_name}-{safe_name}-direct-{entry['id']}"
                messages = build_direct_translation_prompt(entry, ds_name, yaml_path)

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
    safe_name = model_name.replace("/", "_").replace(".", "_")
    out_dir = REPO_ROOT / "translation_eval" / "direct" / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = str(REPO_ROOT / SCENARIOS_YAML)
    n = max_entries or N_ENTRIES

    for ds_name in DATASETS:
        print(f"\n  [{ds_name}] Running direct translation ({model_name})...")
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

                messages = build_direct_translation_prompt(entry, ds_name, yaml_path)
                try:
                    raw = call_llm(model_cfg, messages)
                except Exception as e:
                    print(f"    FAILED {entry['id']}: {e}")
                    raw = ""

                result = {
                    "id": entry["id"],
                    "sentence": entry["sentence"],
                    "tl": entry["tl"],
                    "prop_dict": entry["prop_dict"],
                    "good_trace": entry["good_trace"],
                    "bad_trace": entry["bad_trace"],
                    "prediction": clean_prediction(raw),
                }
                fout.write(json.dumps(result) + "\n")
                fout.flush()

        print(f"    Results: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run direct NL -> grounded LTL translation (no intermediate pipeline steps)"
    )
    parser.add_argument(
        "-m", "--model", required=True,
        help=f"Model name. Available: {list(MODELS.keys())}",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--generate-batch", action="store_true")
    group.add_argument("--run-sync", action="store_true")
    parser.add_argument("-n", "--max-entries", type=int, default=None)
    args = parser.parse_args()

    if args.model not in MODELS:
        print(f"Unknown model '{args.model}'. Available: {list(MODELS.keys())}")
        sys.exit(1)

    model_cfg = MODELS[args.model]

    if args.generate_batch:
        provider = model_cfg["provider"]
        print(f"Generating {provider} direct-translation batch inputs for {args.model}")
        if provider == "openai":
            generate_openai_batch(args.model, model_cfg)
        elif provider == "anthropic":
            generate_anthropic_batch(args.model, model_cfg)
        else:
            print(f"Batch not supported for '{provider}'. Use --run-sync.")
            sys.exit(1)
        print(f"\nSubmit with: python submit_direct_batches.py --model {args.model}")
    else:
        run_sync(args.model, model_cfg, args.max_entries)


if __name__ == "__main__":
    main()
