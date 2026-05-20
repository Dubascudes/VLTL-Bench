#!/usr/bin/env python3
"""
Submit and monitor translation batch jobs for OpenAI and Anthropic.

Results are saved to translation_eval/llm_direct/<model>/<dataset>.jsonl
in the same format used by existing translation results (with a 'prediction' field).

Usage:
    python submit_translation_batches.py --model gpt-5
"""

import argparse
import json
import sys
import time
from pathlib import Path

from config import MODELS, DATASETS, TEST_DIR, OPENAI_API_KEY, ANTHROPIC_API_KEY

REPO_ROOT = Path(__file__).resolve().parent.parent
N_ENTRIES = 500


def load_test_entries(ds_name: str):
    """Load test entries keyed by id."""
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


def submit_openai(model_name: str):
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)

    safe_name = model_name.replace("/", "_").replace(".", "_")
    input_dir = REPO_ROOT / "batch_inputs" / safe_name
    out_dir = REPO_ROOT / "translation_eval" / "llm_direct" / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for ds_name in DATASETS:
        input_path = input_dir / f"{ds_name}_translation.jsonl"
        out_path = out_dir / f"{ds_name}.jsonl"

        if out_path.exists():
            n = sum(1 for _ in open(out_path))
            print(f"  {ds_name}: {out_path} already has {n} results, skipping.")
            continue

        if not input_path.exists():
            print(f"  {ds_name}: input file {input_path} not found, skipping.")
            print(f"    Run: python run_translation.py --model {model_name} --generate-batch")
            continue

        print(f"\n  [{ds_name}] Uploading {input_path}...")
        with open(input_path, "rb") as f:
            uploaded = client.files.create(file=f, purpose="batch")

        batch = client.batches.create(
            input_file_id=uploaded.id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
        )
        print(f"  [{ds_name}] Batch created: {batch.id}")

        while True:
            status = client.batches.retrieve(batch.id)
            counts = status.request_counts
            print(
                f"  [{ds_name}] Status: {status.status}  "
                f"(completed={counts.completed}, failed={counts.failed}, total={counts.total})"
            )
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

        # Download and convert to standard translation format
        test_entries = load_test_entries(ds_name)
        result_content = client.files.content(status.output_file_id)

        with open(out_path, "w") as fout:
            for line in result_content.text.strip().split("\n"):
                resp = json.loads(line)
                cid = resp["custom_id"]
                entry_id = int(cid.split("-")[-1])
                raw = resp["response"]["body"]["choices"][0]["message"]["content"]

                prediction = raw.strip()
                if prediction.startswith("LTL:"):
                    prediction = prediction[4:].strip()
                if prediction.startswith("```"):
                    plines = prediction.splitlines()
                    plines = plines[1:]
                    if plines and plines[-1].strip().startswith("```"):
                        plines = plines[:-1]
                    prediction = "\n".join(plines).strip()

                gt = test_entries.get(entry_id, {})
                result = {
                    "id": entry_id,
                    "sentence": gt.get("sentence", []),
                    "tl": gt.get("tl", []),
                    "masked_tl": gt.get("grounded_tl", []),
                    "grounded_sentence": gt.get("lifted_sentence", []),
                    "lifted_sentence_prop_ids": gt.get("lifted_sentence_prop_ids", []),
                    "prop_dict": gt.get("prop_dict", {}),
                    "good_trace": gt.get("good_trace", []),
                    "bad_trace": gt.get("bad_trace", []),
                    "prediction": prediction,
                }
                fout.write(json.dumps(result) + "\n")

        n = sum(1 for _ in open(out_path))
        print(f"  [{ds_name}] Saved {n} results to {out_path}")


def submit_anthropic(model_name: str):
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    safe_name = model_name.replace("/", "_").replace(".", "_")
    input_dir = REPO_ROOT / "batch_inputs" / safe_name
    out_dir = REPO_ROOT / "translation_eval" / "llm_direct" / safe_name
    out_dir.mkdir(parents=True, exist_ok=True)

    for ds_name in DATASETS:
        input_path = input_dir / f"{ds_name}_translation.jsonl"
        out_path = out_dir / f"{ds_name}.jsonl"

        if out_path.exists():
            n = sum(1 for _ in open(out_path))
            print(f"  {ds_name}: {out_path} already has {n} results, skipping.")
            continue

        if not input_path.exists():
            print(f"  {ds_name}: input file {input_path} not found, skipping.")
            continue

        requests = []
        with open(input_path) as f:
            for line in f:
                requests.append(json.loads(line))

        print(f"\n  [{ds_name}] Submitting {len(requests)} requests...")
        batch = client.messages.batches.create(
            requests=[{"custom_id": r["custom_id"], "params": r["params"]} for r in requests]
        )
        print(f"  [{ds_name}] Batch created: {batch.id}")

        while True:
            batch = client.messages.batches.retrieve(batch.id)
            counts = batch.request_counts
            print(
                f"  [{ds_name}] Status: {batch.processing_status}  "
                f"(succeeded={counts.succeeded}, errored={counts.errored}, "
                f"processing={counts.processing})"
            )
            if batch.processing_status == "ended":
                break
            time.sleep(30)

        test_entries = load_test_entries(ds_name)
        with open(out_path, "w") as fout:
            for result in client.messages.batches.results(batch.id):
                cid = result.custom_id
                entry_id = int(cid.split("-")[-1])

                prediction = ""
                if result.result.type == "succeeded":
                    msg = result.result.message
                    prediction = msg.content[0].text if msg.content else ""
                    prediction = prediction.strip()
                    if prediction.startswith("LTL:"):
                        prediction = prediction[4:].strip()
                    if prediction.startswith("```"):
                        plines = prediction.splitlines()
                        plines = plines[1:]
                        if plines and plines[-1].strip().startswith("```"):
                            plines = plines[:-1]
                        prediction = "\n".join(plines).strip()

                gt = test_entries.get(entry_id, {})
                out_entry = {
                    "id": entry_id,
                    "sentence": gt.get("sentence", []),
                    "tl": gt.get("tl", []),
                    "masked_tl": gt.get("grounded_tl", []),
                    "grounded_sentence": gt.get("lifted_sentence", []),
                    "lifted_sentence_prop_ids": gt.get("lifted_sentence_prop_ids", []),
                    "prop_dict": gt.get("prop_dict", {}),
                    "good_trace": gt.get("good_trace", []),
                    "bad_trace": gt.get("bad_trace", []),
                    "prediction": prediction,
                }
                fout.write(json.dumps(out_entry) + "\n")

        n = sum(1 for _ in open(out_path))
        print(f"  [{ds_name}] Saved {n} results to {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Submit translation batch jobs and retrieve results"
    )
    parser.add_argument("-m", "--model", required=True)
    args = parser.parse_args()

    if args.model not in MODELS:
        print(f"Unknown model '{args.model}'. Available: {list(MODELS.keys())}")
        sys.exit(1)

    model_cfg = MODELS[args.model]
    provider = model_cfg["provider"]
    print(f"Submitting translation batches for {args.model} ({provider})")

    if provider == "openai":
        submit_openai(args.model)
    elif provider == "anthropic":
        submit_anthropic(args.model)
    else:
        print(f"Batch not supported for '{provider}'. Use run_translation.py --run-sync.")
        sys.exit(1)

    print("\nDone!")


if __name__ == "__main__":
    main()
