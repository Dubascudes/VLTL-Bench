#!/usr/bin/env python3
"""
Generate batch input files for grounding evaluation (OpenAI + Anthropic).

Uses the first 500 test entries per dataset (matching existing experiments).

Usage:
    python generate_batch_inputs.py --model gpt-4o --prompt scenario
    python generate_batch_inputs.py --model claude-sonnet --prompt scenario
    python generate_batch_inputs.py --model gpt-4o --prompt fewshot
"""

import argparse
import json
import sys
from pathlib import Path

from config import MODELS, DATASETS, TEST_DIR, SCENARIOS_YAML
from prompts import build_grounding_prompt_scenario, build_grounding_prompt_fewshot
from parse_utils import build_openai_batch_body, build_anthropic_batch_params

REPO_ROOT = Path(__file__).resolve().parent.parent
N_ENTRIES = 500  # Match existing experiments


def load_entries(ds_name: str):
    """Load the first N_ENTRIES from the test set (matching existing experiments)."""
    path = REPO_ROOT / TEST_DIR / f"{ds_name}.jsonl"
    entries = []
    with open(path) as f:
        for line in f:
            entries.append(json.loads(line))
            if len(entries) >= N_ENTRIES:
                break
    return entries


def build_messages(entry, ds_name, prompt_type, yaml_path):
    if prompt_type == "scenario":
        return build_grounding_prompt_scenario(entry, ds_name, yaml_path)
    else:
        return build_grounding_prompt_fewshot(entry, ds_name)


def generate_openai_batch(model_name, model_cfg, prompt_type, out_dir):
    """Generate OpenAI Batch API JSONL files."""
    safe_name = model_name.replace("/", "_").replace(".", "_")
    yaml_path = str(REPO_ROOT / SCENARIOS_YAML)

    for ds_name in DATASETS:
        entries = load_entries(ds_name)
        out_path = out_dir / f"{ds_name}_{prompt_type}.jsonl"

        with open(out_path, "w") as fout:
            for entry in entries:
                custom_id = f"{ds_name}-{safe_name}-{entry['id']}"
                messages = build_messages(entry, ds_name, prompt_type, yaml_path)

                batch_req = {
                    "custom_id": custom_id,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": build_openai_batch_body(model_cfg, messages),
                }
                fout.write(json.dumps(batch_req) + "\n")

        print(f"  {ds_name}: {len(entries)} requests -> {out_path}")


def generate_anthropic_batch(model_name, model_cfg, prompt_type, out_dir):
    """Generate Anthropic Message Batches API JSONL files.

    Anthropic batches are submitted via the SDK (not file upload), but we
    write one JSONL file per dataset so the submit script can read them.
    Each line is one request in Anthropic's format:
      {"custom_id": "...", "params": {"model": "...", "max_tokens": ..., "system": "...", "messages": [...]}}
    """
    safe_name = model_name.replace("/", "_").replace(".", "_")
    yaml_path = str(REPO_ROOT / SCENARIOS_YAML)

    for ds_name in DATASETS:
        entries = load_entries(ds_name)
        out_path = out_dir / f"{ds_name}_{prompt_type}.jsonl"

        with open(out_path, "w") as fout:
            for entry in entries:
                custom_id = f"{ds_name}-{safe_name}-{entry['id']}"
                messages = build_messages(entry, ds_name, prompt_type, yaml_path)

                # Anthropic separates system from messages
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


def main():
    parser = argparse.ArgumentParser(
        description="Generate batch input files for grounding eval (OpenAI + Anthropic)"
    )
    parser.add_argument(
        "-m", "--model", required=True,
        help=f"Model name. Available: {list(MODELS.keys())}",
    )
    parser.add_argument(
        "-p", "--prompt", default="scenario", choices=["scenario", "fewshot"],
    )
    parser.add_argument(
        "-o", "--output-dir", default=None,
        help="Output directory (default: batch_inputs/<model>/)",
    )
    args = parser.parse_args()

    if args.model not in MODELS:
        print(f"Unknown model '{args.model}'. Available: {list(MODELS.keys())}")
        sys.exit(1)

    model_cfg = MODELS[args.model]
    provider = model_cfg["provider"]

    if provider not in ("openai", "anthropic"):
        print(f"Batch generation only supports openai and anthropic providers.")
        sys.exit(1)

    safe_name = args.model.replace("/", "_").replace(".", "_")
    out_dir = Path(args.output_dir) if args.output_dir else REPO_ROOT / "batch_inputs" / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating {provider} batch inputs for {args.model} ({args.prompt} prompt)")
    print(f"  {N_ENTRIES} entries per dataset (matching existing experiments)\n")

    if provider == "openai":
        generate_openai_batch(args.model, model_cfg, args.prompt, out_dir)
        print(f"\nNext step: submit with")
        print(f"  python submit_batches.py --model {args.model} --prompt {args.prompt}")
    else:
        generate_anthropic_batch(args.model, model_cfg, args.prompt, out_dir)
        print(f"\nNext step: submit with")
        print(f"  python submit_batches.py --model {args.model} --prompt {args.prompt}")


if __name__ == "__main__":
    main()
