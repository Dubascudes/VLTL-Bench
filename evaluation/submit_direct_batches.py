#!/usr/bin/env python3
"""
Submit and monitor direct NL -> grounded LTL batch jobs.

Results saved to translation_eval/direct/<model>/<dataset>.jsonl

Usage:
    python submit_direct_batches.py --model gpt-5
"""

import argparse
import json
import sys
import time
from pathlib import Path

from config import MODELS, DATASETS, TEST_DIR, OPENAI_API_KEY, ANTHROPIC_API_KEY
from run_direct_translation import clean_prediction

REPO_ROOT = Path(__file__).resolve().parent.parent
N_ENTRIES = 500


def load_test_entries(ds_name: str):
    path = REPO_ROOT / TEST_DIR / f"{ds_name}.jsonl"
    entries = {}
    count = 0
    with open(path) as f:
        for line in f:
            e = json.loads(line)
            entries[e["id"]] = e
            count += 1
            if count >= N_ENTRIES:
                break
    return entries


def _write_result(fout, entry_id, prediction, test_entries):
    gt = test_entries.get(entry_id, {})
    result = {
        "id": entry_id,
        "sentence": gt.get("sentence", []),
        "tl": gt.get("tl", []),
        "prop_dict": gt.get("prop_dict", {}),
        "good_trace": gt.get("good_trace", []),
        "bad_trace": gt.get("bad_trace", []),
        "prediction": prediction,
    }
    fout.write(json.dumps(result) + "\n")


def submit_openai(model_name: str):
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)

    safe_name = model_name.replace("/", "_").replace(".", "_")
    input_dir = REPO_ROOT / "batch_inputs" / safe_name
    out_dir = REPO_ROOT / "translation_eval" / "direct" / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for ds_name in DATASETS:
        input_path = input_dir / f"{ds_name}_direct.jsonl"
        out_path = out_dir / f"{ds_name}.jsonl"

        if out_path.exists():
            n = sum(1 for _ in open(out_path))
            print(f"  {ds_name}: already has {n} results, skipping.")
            continue
        if not input_path.exists():
            print(f"  {ds_name}: no input file. Run: python run_direct_translation.py --model {model_name} --generate-batch")
            continue

        print(f"\n  [{ds_name}] Uploading...")
        with open(input_path, "rb") as f:
            uploaded = client.files.create(file=f, purpose="batch")

        batch = client.batches.create(
            input_file_id=uploaded.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
        )
        print(f"  [{ds_name}] Batch: {batch.id}")

        while True:
            status = client.batches.retrieve(batch.id)
            counts = status.request_counts
            print(f"  [{ds_name}] {status.status} (done={counts.completed}/{counts.total})")
            if status.status in ("completed", "failed", "expired", "cancelled"):
                break
            time.sleep(30)

        if status.status != "completed":
            print(f"  [{ds_name}] Batch {status.status}!")
            continue

        if not status.output_file_id:
            print(f"  [{ds_name}] No output file (all requests failed).")
            if status.error_file_id:
                err_content = client.files.content(status.error_file_id)
                first_err = err_content.text.strip().split("\n")[0]
                print(f"  [{ds_name}] First error: {first_err[:300]}")
            continue

        test_entries = load_test_entries(ds_name)
        result_content = client.files.content(status.output_file_id)

        with open(out_path, "w") as fout:
            for line in result_content.text.strip().split("\n"):
                resp = json.loads(line)
                entry_id = int(resp["custom_id"].split("-")[-1])
                raw = resp["response"]["body"]["choices"][0]["message"]["content"]
                _write_result(fout, entry_id, clean_prediction(raw), test_entries)

        print(f"  [{ds_name}] Saved {sum(1 for _ in open(out_path))} results")


def submit_anthropic(model_name: str):
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    safe_name = model_name.replace("/", "_").replace(".", "_")
    input_dir = REPO_ROOT / "batch_inputs" / safe_name
    out_dir = REPO_ROOT / "translation_eval" / "direct" / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for ds_name in DATASETS:
        input_path = input_dir / f"{ds_name}_direct.jsonl"
        out_path = out_dir / f"{ds_name}.jsonl"

        if out_path.exists():
            n = sum(1 for _ in open(out_path))
            print(f"  {ds_name}: already has {n} results, skipping.")
            continue
        if not input_path.exists():
            print(f"  {ds_name}: no input file.")
            continue

        requests = [json.loads(l) for l in open(input_path)]
        print(f"\n  [{ds_name}] Submitting {len(requests)} requests...")

        batch = client.messages.batches.create(
            requests=[{"custom_id": r["custom_id"], "params": r["params"]} for r in requests]
        )
        print(f"  [{ds_name}] Batch: {batch.id}")

        while True:
            batch = client.messages.batches.retrieve(batch.id)
            c = batch.request_counts
            print(f"  [{ds_name}] {batch.processing_status} (ok={c.succeeded}, err={c.errored}, pending={c.processing})")
            if batch.processing_status == "ended":
                break
            time.sleep(30)

        test_entries = load_test_entries(ds_name)
        with open(out_path, "w") as fout:
            for result in client.messages.batches.results(batch.id):
                entry_id = int(result.custom_id.split("-")[-1])
                prediction = ""
                if result.result.type == "succeeded":
                    msg = result.result.message
                    prediction = clean_prediction(msg.content[0].text if msg.content else "")
                _write_result(fout, entry_id, prediction, test_entries)

        print(f"  [{ds_name}] Saved {sum(1 for _ in open(out_path))} results")


def main():
    parser = argparse.ArgumentParser(description="Submit direct translation batches")
    parser.add_argument("-m", "--model", required=True)
    args = parser.parse_args()

    if args.model not in MODELS:
        print(f"Unknown model. Available: {list(MODELS.keys())}")
        sys.exit(1)

    model_cfg = MODELS[args.model]
    provider = model_cfg["provider"]
    print(f"Submitting direct-translation batches for {args.model} ({provider})")

    if provider == "openai":
        submit_openai(args.model)
    elif provider == "anthropic":
        submit_anthropic(args.model)
    else:
        print(f"Use --run-sync for provider '{provider}'.")
        sys.exit(1)


if __name__ == "__main__":
    main()
