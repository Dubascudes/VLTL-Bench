"""Shared utilities for grounding evaluation results and batch request building."""

import json
import re


def build_openai_batch_body(model_cfg: dict, messages: list) -> dict:
    """Build the 'body' dict for an OpenAI batch request, omitting
    unsupported params (e.g. temperature/max_tokens for GPT-5 reasoning models)."""
    body = {
        "model": model_cfg["model_id"],
        "messages": messages,
    }
    # GPT-5 doesn't support max_tokens, max_output_tokens, or temperature
    # on the chat completions endpoint. Only include when explicitly configured.
    if "max_tokens" in model_cfg:
        body["max_tokens"] = model_cfg["max_tokens"]
    if "temperature" in model_cfg:
        body["temperature"] = model_cfg["temperature"]
    return body


def build_anthropic_batch_params(model_cfg: dict, system_text: str, user_messages: list) -> dict:
    """Build the 'params' dict for an Anthropic batch request."""
    params = {
        "model": model_cfg["model_id"],
        "max_tokens": model_cfg.get("max_tokens", 1024),
        "system": system_text,
        "messages": user_messages,
    }
    if "temperature" in model_cfg:
        params["temperature"] = model_cfg["temperature"]
    return params


def parse_grounding_response(raw: str) -> dict:
    """
    Parse a model's grounding response into a prop_dict.

    Handles:
      - Clean JSON
      - JSON wrapped in ```json ... ``` code fences
      - JSON embedded after chain-of-thought reasoning text
      - "prop_dict:" prefix before JSON

    Returns the parsed dict, or None on failure.
    """
    clean = raw.strip()

    # Strategy 1: strip leading code fence and parse
    if clean.startswith("```"):
        lines = clean.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        clean = "\n".join(lines)
    if clean.lstrip().startswith("prop_dict"):
        idx = clean.find("{")
        if idx >= 0:
            clean = clean[idx:]
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass

    # Strategy 2: extract JSON from a code fence anywhere in the text
    fence_match = re.search(r"```(?:json)?\s*\n(.*?)\n```", raw, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except json.JSONDecodeError:
            pass

    # Strategy 3: find the outermost { ... } containing prop_ keys
    first_brace = raw.find("{")
    last_brace = raw.rfind("}")
    if first_brace >= 0 and last_brace > first_brace:
        candidate = raw[first_brace:last_brace + 1]
        try:
            parsed = json.loads(candidate)
            if any(k.startswith("prop_") for k in parsed):
                return parsed
        except json.JSONDecodeError:
            pass

    return None
