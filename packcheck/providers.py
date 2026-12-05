"""Minimal, dependency-free model API adapters (stdlib urllib only).

Ported from the PackCheck pilot runner, which was exercised live against Gemini
and OpenRouter. Keys are read from environment variables only and redacted from
any logged error text. Request builders never receive answers or scene metadata.
"""
from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request

ENDPOINTS = {
    "openai": "https://api.openai.com/v1/responses",
    "anthropic": "https://api.anthropic.com/v1/messages",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "mistral": "https://api.mistral.ai/v1/chat/completions",
}
CHAT_COMPAT = {"openrouter", "mistral", "mock"}   # mock: offline, see mock.py
KEY_NAMES = {
    "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY", "mistral": "MISTRAL_API_KEY",
    "mock": None,   # offline mock provider: no key, no network
}
MODEL_LIST_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
    "openrouter": "https://openrouter.ai/api/v1/models",
    "mistral": "https://api.mistral.ai/v1/models",
}
GEMINI_REFUSAL_REASONS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"}
RETRYABLE_HTTP = {429, 500, 502, 503, 504, 529}


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def endpoint_for(provider: str, model: str) -> str:
    if provider == "gemini":
        if not model or not all(ch.isalnum() or ch in "-._" for ch in model):
            raise ValueError("Gemini model ID may contain only letters, digits, '-', '.' and '_'.")
        return ENDPOINTS["gemini"].format(model=model)
    return ENDPOINTS[provider]


def request_payload(provider, model, prompt, png, max_tokens):
    """png: image bytes (PNG, or JPEG for degraded datasets - sniffed from the header)."""
    b64 = base64.b64encode(png).decode("ascii") if png is not None else None
    mime = "image/jpeg" if png is not None and png[:2] == bytes([0xFF, 0xD8]) else "image/png"
    if provider == "openai":
        content = [{"type": "input_image", "image_url": f"data:{mime};base64," + b64, "detail": "high"}] if b64 else []
        content.append({"type": "input_text", "text": prompt})
        return {"model": model, "max_output_tokens": max_tokens, "store": False,
                "input": [{"role": "user", "content": content}]}
    if provider in CHAT_COMPAT:
        content = [{"type": "image_url", "image_url": {"url": f"data:{mime};base64," + b64}}] if b64 else []
        content.append({"type": "text", "text": prompt})
        return {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": content}]}
    if provider == "gemini":
        parts = [{"inline_data": {"mime_type": mime, "data": b64}}] if b64 else []
        parts.append({"text": prompt})
        # JSON mime type only removes markdown fences; the answer schema is still checked strictly.
        return {"contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"maxOutputTokens": max_tokens, "responseMimeType": "application/json"}}
    content = [{"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}}] if b64 else []
    content.append({"type": "text", "text": prompt})
    return {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": content}]}


def call(provider, model, payload, api_key, timeout):
    """POST with a hard wall-clock deadline.

    urllib's timeout applies to each socket read, so a server that trickles bytes
    can hold a request open far longer (observed: 75 min with timeout=300). The
    request runs in a daemon thread; if the deadline passes we raise TimeoutError
    and move on (the abandoned thread cannot block interpreter exit).
    """
    box = {}

    def worker():
        try:
            box["result"] = _call_once(provider, model, payload, api_key, timeout)
        except BaseException as exc:  # re-raised in the caller's thread
            box["error"] = exc

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise TimeoutError(f"no complete response within {timeout:g}s (hard deadline)")
    if "error" in box:
        raise box["error"]
    return box["result"]


def _call_once(provider, model, payload, api_key, timeout):
    if provider == "mock":
        from . import mock
        return mock.respond(model, payload, timeout)
    headers = {"Content-Type": "application/json"}
    if provider == "openai" or provider in CHAT_COMPAT:
        headers["Authorization"] = "Bearer " + api_key
    elif provider == "gemini":
        headers["x-goog-api-key"] = api_key  # header, never in the URL
    else:
        headers.update({"x-api-key": api_key, "anthropic-version": "2023-06-01"})
    req = urllib.request.Request(endpoint_for(provider, model), data=canonical(payload).encode("utf-8"),
                                 headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    if not isinstance(result, dict):
        raise ValueError("Provider returned a non-object JSON response.")
    return result


def response_text(provider, response):
    if provider == "openai":
        blocks = [b for item in response.get("output", []) if item.get("type") == "message"
                  for b in item.get("content", [])]
        return "\n".join(b["text"] for b in blocks if b.get("type") == "output_text" and isinstance(b.get("text"), str))
    if provider in CHAT_COMPAT:
        message = (response.get("choices") or [{}])[0].get("message") or {}
        text = message.get("content")
        if isinstance(text, list):
            text = "".join(b.get("text", "") for b in text if isinstance(b, dict) and b.get("type") == "text")
        return text if isinstance(text, str) else ""
    if provider == "gemini":
        parts = (((response.get("candidates") or [{}])[0].get("content")) or {}).get("parts", [])
        return "".join(p["text"] for p in parts if isinstance(p.get("text"), str) and not p.get("thought"))
    return "\n".join(b["text"] for b in response.get("content", [])
                     if b.get("type") == "text" and isinstance(b.get("text"), str))


def refused(provider, response):
    if provider == "openai":
        return any(b.get("type") == "refusal" for item in response.get("output", [])
                   if item.get("type") == "message" for b in item.get("content", []))
    if provider in CHAT_COMPAT:
        choice = (response.get("choices") or [{}])[0]
        return bool((choice.get("message") or {}).get("refusal")) or choice.get("finish_reason") == "content_filter"
    if provider == "gemini":
        if (response.get("promptFeedback") or {}).get("blockReason"):
            return True
        return (response.get("candidates") or [{}])[0].get("finishReason") in GEMINI_REFUSAL_REASONS
    return response.get("stop_reason") == "refusal"


def response_meta(provider, response):
    if provider == "gemini":
        first = (response.get("candidates") or [{}])[0]
        return {"returned_model": response.get("modelVersion"), "usage": response.get("usageMetadata"),
                "stop_reason": first.get("finishReason") or (response.get("promptFeedback") or {}).get("blockReason")}
    if provider in CHAT_COMPAT:
        first = (response.get("choices") or [{}])[0]
        return {"returned_model": response.get("model"), "usage": response.get("usage"),
                "stop_reason": first.get("finish_reason")}
    return {"returned_model": response.get("model"), "usage": response.get("usage"),
            "stop_reason": response.get("stop_reason") or response.get("incomplete_details")}


def list_models(provider, api_key, timeout=60):
    headers = {"x-goog-api-key": api_key} if provider == "gemini" else {"Authorization": "Bearer " + api_key}
    req = urllib.request.Request(MODEL_LIST_URLS[provider], headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        listing = json.loads(resp.read().decode("utf-8"))
    out = []
    if provider == "gemini":
        for m in listing.get("models", []):
            if "generateContent" in m.get("supportedGenerationMethods", []):
                out.append(m["name"].removeprefix("models/"))
    elif provider == "openrouter":
        for m in listing.get("data", []):
            if "image" in ((m.get("architecture") or {}).get("input_modalities") or []):
                p = m.get("pricing") or {}
                free = str(p.get("prompt")) in {"0", "0.0"} and str(p.get("completion")) in {"0", "0.0"}
                out.append(f"{m.get('id')} | {'FREE' if free else 'paid'}")
    else:
        out = [m.get("id") for m in listing.get("data", []) if (m.get("capabilities") or {}).get("vision")]
    return out
