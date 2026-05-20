"""
Model and provider configuration for VLTL-Bench evaluation.

Supported providers:
  - openai:    Uses the OpenAI API (set OPENAI_API_KEY)
  - anthropic: Uses the Anthropic API (set ANTHROPIC_API_KEY)
  - local:     Uses an OpenAI-compatible local server (e.g. vLLM, ollama)
               Set LOCAL_API_BASE to the server URL (default http://localhost:8000/v1)
"""

import os

# ---------------------------------------------------------------------------
# Model registry — add new models here
# ---------------------------------------------------------------------------
MODELS = {
    "gpt-4o": {
        "provider": "openai",
        "model_id": "gpt-4o",
        "max_tokens": 1024,
        "temperature": 0.0,
    },
    "gpt-5": {
        "provider": "openai",
        "model_id": "gpt-5.4",
        # GPT-5 models do not support max_tokens, max_output_tokens,
        # or temperature on the chat completions endpoint
    },
    "claude-sonnet": {
        "provider": "anthropic",
        "model_id": "claude-sonnet-4-20250514",
        "max_tokens": 1024,
        "temperature": 0.0,
    },
    "llama-3.1-8b": {
        "provider": "local",
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "max_tokens": 1024,
        "temperature": 0.0,
    },
}

# ---------------------------------------------------------------------------
# Provider settings
# ---------------------------------------------------------------------------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
LOCAL_API_BASE = os.environ.get("LOCAL_API_BASE", "http://localhost:8000/v1")

# ---------------------------------------------------------------------------
# Dataset paths (relative to repo root)
# ---------------------------------------------------------------------------
TEST_DIR = "VLTL-Bench/test"
SCENARIOS_YAML = "dataset_generators/scenarios.yaml"

DATASETS = ["search_and_rescue", "traffic_light", "warehouse"]
