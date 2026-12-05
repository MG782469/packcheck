"""Offline mock model provider, for end-to-end and fault-injection tests.

`--provider mock` runs the whole evaluation pipeline (payload building, leak
guard, hard deadline, retry/backoff, strict parsing, scoring, resume) with no
network and no API key. The mock sees exactly what a real model sees: the wire
payload. It never reads the dataset, the scene or the answer key.

Models (pick with --model):
  mock-pixel      answers from the image using the independent pixel verifier
                  (facts condition: from the text facts; no_image: abstains).
                  A "perfect perception" reference: it should score 100%.
  mock-constant   always answers ["A"]  (a guesser; pair metrics expose it)
  mock-malformed  returns prose instead of JSON           -> format_error
  mock-error      returns a provider error object         -> provider_error
  mock-429        HTTP 429 on the first attempt per task, then mock-pixel
  mock-503        HTTP 503 on every attempt               -> http_error after retries
  mock-hang       never answers                           -> transport_error (deadline)
  mock-chaos      per task, a seeded mix of all of the above
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import time
import urllib.error

from . import grammar as G

MODELS = ("mock-pixel", "mock-constant", "mock-malformed", "mock-error",
          "mock-429", "mock-503", "mock-hang", "mock-chaos")
CHAOS_MIX = ("mock-pixel", "mock-pixel", "mock-pixel", "mock-constant",
             "mock-malformed", "mock-error", "mock-429", "mock-503")
_attempts: dict[str, int] = {}   # payload hash -> attempts seen (for 429-then-ok)


def _chat(text):
    """OpenAI-chat-shaped response, so the CHAT_COMPAT parsers handle it."""
    return {"model": "packcheck-mock", "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0}}


def _http_error(code):
    body = io.BytesIO(json.dumps({"error": f"mock HTTP {code}"}).encode())
    return urllib.error.HTTPError("mock://packcheck", code, f"mock {code}", {}, body)


def _visible(payload):
    """Return (prompt text, image bytes or None) from a chat-style payload."""
    text, png = "", None
    for part in payload["messages"][0]["content"]:
        if part.get("type") == "text":
            text += part["text"]
        elif part.get("type") == "image_url":
            png = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
    return text, png


def _answer_from_facts(text):
    facts = json.loads(text[text.index("{", text.index("Structured facts")):])
    by_label = {G.CATALOG[s]["label"]: s for s in G.CATALOG}
    answer = []
    for s in G.SHIPMENTS:
        want = {k: v for k, v in facts["orders"][s].items() if v}
        have = {}
        for label in facts["items_by_shipment"][s]:
            have[label] = have.get(label, 0) + 1
        if want == have and all(k in by_label for k in have):
            answer.append(s)
    return sorted(answer)


def _pixel_answer(payload):
    from . import verify   # the verifier only: never the generator or the dataset
    text, png = _visible(payload)
    if "Structured facts" in text:
        return {"answer": _answer_from_facts(text)}
    if png is None or png[:2] == bytes([0xFF, 0xD8]):
        return {"answer": None}            # no image (or lossy JPEG): abstain
    ownership = "tag" if "letter tag" in text else "box"
    return {"answer": verify.read_scene(io.BytesIO(png), ownership)["answer"]}


def respond(model, payload, timeout):
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    if model == "mock-chaos":
        model = CHAOS_MIX[int(key[:8], 16) % len(CHAOS_MIX)]
    if model == "mock-pixel":
        return _chat(json.dumps(_pixel_answer(payload)))
    if model == "mock-constant":
        return _chat('{"answer": ["A"]}')
    if model == "mock-malformed":
        return _chat("Sure! Looking at the image, shipment A matches.")
    if model == "mock-error":
        return {"error": {"code": 500, "message": "mock provider error"}}
    if model == "mock-429":
        _attempts[key] = _attempts.get(key, 0) + 1
        if _attempts[key] == 1:
            raise _http_error(429)
        return _chat(json.dumps(_pixel_answer(payload)))
    if model == "mock-503":
        raise _http_error(503)
    if model == "mock-hang":
        time.sleep(timeout + 60)           # the caller's hard deadline fires first
        return _chat('{"answer": []}')
    raise ValueError(f"unknown mock model {model!r}; choose from {', '.join(MODELS)}")
