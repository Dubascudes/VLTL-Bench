"""
Unified LLM client that dispatches to OpenAI, Anthropic, or a local
OpenAI-compatible server depending on model config.
"""

import time
from typing import Dict, List

from config import OPENAI_API_KEY, ANTHROPIC_API_KEY, LOCAL_API_BASE


def _call_openai(model_id: str, messages: List[Dict], max_tokens: int = None,
                 temperature: float = None) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)
    kwargs = dict(model=model_id, messages=messages)
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if temperature is not None:
        kwargs["temperature"] = temperature
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content


def _call_anthropic(model_id: str, messages: List[Dict], max_tokens: int = None,
                    temperature: float = None) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    system_text = ""
    user_messages = []
    for m in messages:
        if m["role"] == "system":
            system_text = m["content"]
        else:
            user_messages.append(m)

    kwargs = dict(model=model_id, max_tokens=max_tokens or 1024,
                  system=system_text, messages=user_messages)
    if temperature is not None:
        kwargs["temperature"] = temperature
    resp = client.messages.create(**kwargs)
    return resp.content[0].text


def _call_local(model_id: str, messages: List[Dict], max_tokens: int = None,
                temperature: float = None) -> str:
    from openai import OpenAI
    client = OpenAI(base_url=LOCAL_API_BASE, api_key="not-needed")
    kwargs = dict(model=model_id, messages=messages)
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if temperature is not None:
        kwargs["temperature"] = temperature
    resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content


_DISPATCH = {
    "openai": _call_openai,
    "anthropic": _call_anthropic,
    "local": _call_local,
}


def call_llm(model_cfg: Dict, messages: List[Dict], retries: int = 3) -> str:
    """
    Send a chat-completion request to the configured provider.
    Returns the assistant's response text.
    """
    fn = _DISPATCH[model_cfg["provider"]]
    temp = model_cfg.get("temperature")  # None if not set (e.g. GPT-5)
    max_tok = model_cfg.get("max_tokens")  # None if not set (e.g. GPT-5)
    for attempt in range(retries):
        try:
            return fn(
                model_cfg["model_id"],
                messages,
                max_tok,
                temp,
            )
        except Exception as e:
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            print(f"  Retry {attempt+1}/{retries} after error: {e}  (waiting {wait}s)")
            time.sleep(wait)
