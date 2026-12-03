"""Run vision models on a certified dataset and score them strictly.

Conditions:
  image    -- question + PNG (the real test)
  facts    -- question + text facts, no image (removes perception)
  no_image -- question only (detects guessing / answer priors)

Results are appended to a JSONL file keyed by a content hash, so runs resume and a
completed answer is never re-rolled. Only service failures (HTTP 429/5xx) are
retried, with bounded backoff, before any model answer exists.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from . import providers as P
from .dataset import load_tasks

PROTOCOL = "packcheck-eval-1"
SERVICE_FAILURES = {"http_error", "transport_error", "provider_error"}
BACKOFF = (15, 45, 90)


def digest(value) -> str:
    if isinstance(value, str):
        value = value.encode("utf-8")
    return hashlib.sha256(value).hexdigest()


def parse_answer(raw: str):
    """Strict contract: one JSON object, exactly one key "answer", a unique A/B list or null."""
    def unique_keys(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("duplicate key")
            result[k] = v
        return result
    try:
        parsed = json.loads(raw.strip(), object_pairs_hook=unique_keys)
    except (ValueError, TypeError, AttributeError):
        return "format_error", None
    if not isinstance(parsed, dict) or set(parsed) != {"answer"}:
        return "format_error", None
    answer = parsed["answer"]
    if answer is None:
        return "abstention", None
    if not isinstance(answer, list) or any(type(x) is not str or x not in {"A", "B"} for x in answer):
        return "format_error", None
    if len(set(answer)) != len(answer):
        return "format_error", None
    return "completed", sorted(answer)


def visible_input(task, dataset_dir, condition):
    """Explicit allow-list of what a model may see."""
    text = task["question"]
    if condition == "facts":
        text += "\n\nStructured observations of the scene:\n" + task["facts_text"]
    png = (Path(dataset_dir) / task["image"]).read_bytes() if condition == "image" else None
    return text, png


def plan(tasks, dataset_dir, args):
    records = []
    for t in tasks:
        prompt, png = visible_input(t, dataset_dir, args.condition)
        settings = {"max_output_tokens": args.max_output_tokens, "temperature": "provider_default"}
        key = {"protocol": PROTOCOL, "provider": args.provider, "model": args.model,
               "condition": args.condition, "task_id": t["task_id"], "image_sha256": t["image_sha256"],
               "prompt_sha256": digest(prompt), "settings": settings, "repeat_id": args.repeat_id}
        rec = dict(key)
        rec.update({"run_key": digest(P.canonical(key)), "group_id": t["group_id"], "variant": t["variant"],
                    "family": t["family"], "difficulty": t["difficulty"],
                    "reference_answer": sorted(t["expected_answer"])})
        payload = P.request_payload(args.provider, args.model, prompt, png, args.max_output_tokens)
        wire = P.canonical(payload)
        for leak in ('"expected_answer"', '"scene"', '"owner"', '"group_seed"', '"certification"'):
            assert leak not in wire, f"hidden field {leak} reached a model payload"
        records.append((rec, payload))
    return records


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def run(args):
    tasks = load_tasks(args.dataset)
    if args.tasks:
        wanted = set(args.tasks.split(","))
        tasks = [t for t in tasks if t["task_id"] in wanted]
    if args.families:
        fams = set(args.families.split(","))
        tasks = [t for t in tasks if t["family"] in fams]
    previous = {r["run_key"]: r for r in read_jsonl(args.out)}
    todo = [(r, p) for r, p in plan(tasks, args.dataset, args)
            if r["run_key"] not in previous
            or (args.retry_errors and previous[r["run_key"]]["status"] in SERVICE_FAILURES)]
    todo = todo[:args.max_requests]
    if args.dry_run:
        return {"dry_run": True, "network_requests": 0, "planned": len(todo),
                "tasks": [r["task_id"] for r, _ in todo]}
    if not todo:
        return {"planned": 0, "note": "nothing new to run; completed answers are not re-rolled"}
    key_name = P.KEY_NAMES[args.provider]
    api_key = os.environ.get(key_name, "")
    if not api_key:
        raise SystemExit(f"{key_name} is not set. Use --dry-run for a local preview.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as stream:
        for rec, payload in todo:
            started = time.perf_counter()
            rec.update({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "status": None,
                        "correct": None, "parsed_answer": None, "automatic_retries": 0})
            try:
                while True:
                    try:
                        response = P.call(args.provider, args.model, payload, api_key, args.timeout)
                        break
                    except urllib.error.HTTPError as exc:
                        n = rec["automatic_retries"]
                        if exc.code not in P.RETRYABLE_HTTP or n >= min(args.service_retries, len(BACKOFF)):
                            raise
                        rec["automatic_retries"] += 1
                        print(f"{rec['task_id']}: HTTP {exc.code}, retry {n + 1} in {BACKOFF[n]}s", flush=True)
                        time.sleep(BACKOFF[n])
                rec.update(P.response_meta(args.provider, response))
                rec["raw_response"] = response
                if response.get("error") or response.get("status") in {"failed", "cancelled"}:
                    rec["status"] = "provider_error"
                else:
                    raw = P.response_text(args.provider, response)
                    status, answer = parse_answer(raw)
                    if P.refused(args.provider, response):
                        status, answer = "refusal", None
                    rec.update({"raw_text": raw, "status": status, "parsed_answer": answer,
                                "correct": status == "completed" and answer == rec["reference_answer"]})
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace").replace(api_key, "[REDACTED]")
                rec.update({"status": "http_error", "http_status": exc.code, "error_body": body[:2000]})
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                rec.update({"status": "transport_error", "error": str(exc).replace(api_key, "[REDACTED]")})
            rec["latency_seconds"] = round(time.perf_counter() - started, 3)
            stream.write(json.dumps(rec) + "\n")
            stream.flush()
            print(f"{rec['task_id']}: {rec['status']}; correct={rec['correct']}; {rec['latency_seconds']}s", flush=True)
    return summarize([args.out])


def summarize(paths):
    rows = []
    for p in paths:
        rows.extend(read_jsonl(p))
    latest = {r["run_key"]: r for r in rows}
    groups = defaultdict(list)
    for r in latest.values():
        groups[(r["provider"], r["model"], r["condition"], json.dumps(r["settings"], sort_keys=True))].append(r)
    reports = []
    for (provider, model, condition, settings), recs in sorted(groups.items()):
        assessed = [r for r in recs if r["status"] not in SERVICE_FAILURES]
        by = lambda field: {k: {"n": len(v), "correct": sum(x["correct"] is True for x in v)}
                            for k, v in _group(assessed, field).items()}
        per_group = defaultdict(dict)
        for r in assessed:
            per_group[r["group_id"]][r["variant"]] = r
        cf = [g for g in per_group.values() if "original" in g and "counterfactual" in g]
        inv = [g for g in per_group.values() if "original" in g and "invariant" in g]
        reports.append({
            "provider": provider, "model": model, "condition": condition, "settings": json.loads(settings),
            "attempted": len(recs), "assessed": len(assessed),
            "service_failures": len(recs) - len(assessed),
            "status_counts": dict(Counter(r["status"] for r in recs)),
            "accuracy": _ratio(sum(r["correct"] is True for r in assessed), len(assessed)),
            "by_family": by("family"), "by_variant": by("variant"),
            "counterfactual_pairs": len(cf),
            "counterfactual_both_correct": sum(all(g[v]["correct"] is True for v in ("original", "counterfactual")) for g in cf),
            "counterfactual_same_answer": sum(g["original"]["parsed_answer"] == g["counterfactual"]["parsed_answer"]
                                              and g["original"]["status"] == "completed" for g in cf),
            "invariant_pairs": len(inv),
            "invariant_both_correct": sum(all(g[v]["correct"] is True for v in ("original", "invariant")) for g in inv),
        })
    return {"reports": reports,
            "note": "Pair metrics need both images assessed. A changed answer is not success unless both are correct."}


def _group(rows, field):
    out = defaultdict(list)
    for r in rows:
        out[r[field]].append(r)
    return out


def _ratio(a, b):
    return round(a / b, 4) if b else None
