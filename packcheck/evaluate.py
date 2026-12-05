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

from . import generator as gen
from . import grammar as G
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


# --- count-first prompt style ----------------------------------------------------
# Asks the model to report what it SEES (per-shipment SKU counts) before answering.
# Scoring those counts against the truth splits every error into
#   perception (counts wrong)  vs  reasoning (counts right, answer inconsistent).

COUNT_FIRST_CONTRACT = (
    "Which shipments, A and/or B, exactly match their displayed individual orders? "
    "Every required item must be present and no extra items are allowed. "
    "Return only one JSON object with exactly two keys. "
    "\"inventory\": an object with keys \"A\" and \"B\"; each maps every SKU shown on the "
    "order cards, using the card's name (for example \"H\" or \"CIRCLE\"), to the number of "
    "items of that SKU the shipment actually has. "
    "\"answer\": an array of unique matching shipment IDs in alphabetical order; use an "
    "empty array if neither matches."
)
PROMPT_STYLES = ("standard", "count_first")


def sku_from_name(name):
    """Map a model-written SKU name ('SKU H', 'Part h', 'Blue circle', 'CIRCLE') to a SKU id."""
    if not isinstance(name, str):
        return None
    n = name.strip().lower()
    for prefix in ("sku ", "part ", "blue ", "orange ", "green "):
        if n.startswith(prefix):
            n = n[len(prefix):]
    for sku in G.CATALOG:
        if n == sku.lower():
            return sku
    return None


def parse_count_first(raw):
    """Returns (status, answer, inventory) - inventory is {shipment: {sku: int}} or None."""
    try:
        parsed = json.loads(raw.strip())
    except (ValueError, TypeError, AttributeError):
        return "format_error", None, None
    if not isinstance(parsed, dict) or set(parsed) != {"inventory", "answer"}:
        return "format_error", None, None
    status, answer = parse_answer(json.dumps({"answer": parsed["answer"]}))
    inv_raw, inv = parsed["inventory"], {}
    if isinstance(inv_raw, dict) and set(inv_raw) == set(G.SHIPMENTS):
        for s in G.SHIPMENTS:
            row = inv_raw[s]
            if not isinstance(row, dict):
                inv = None
                break
            inv[s] = {}
            for k, v in row.items():
                sku = sku_from_name(k)
                if sku is None or type(v) is not int or v < 0 or sku in inv[s]:
                    inv = None
                    break
                inv[s][sku] = v
            if inv is None:
                break
    else:
        inv = None
    return status, answer, inv


def score_inventory(inv, reference_inventory, orders):
    """inventory_exact: counts match the truth. self_consistent: answer follows from own counts."""
    if inv is None:
        return {"inventory_exact": False, "implied_answer": None}
    norm = lambda d: {k: v for k, v in d.items() if v}
    exact = all(norm(inv.get(s, {})) == norm(reference_inventory[s]) for s in G.SHIPMENTS)
    implied = sorted(s for s in G.SHIPMENTS if norm(inv.get(s, {})) == norm(orders[s]))
    return {"inventory_exact": exact, "implied_answer": implied}


def visible_input(task, dataset_dir, condition, prompt_style="standard"):
    """Explicit allow-list of what a model may see."""
    text = task["question"]
    if prompt_style == "count_first":
        assert gen.ANSWER_CONTRACT in text
        text = text.replace(gen.ANSWER_CONTRACT, COUNT_FIRST_CONTRACT)
    if condition == "facts":
        text += "\n\nStructured observations of the scene:\n" + task["facts_text"]
    png = (Path(dataset_dir) / task["image"]).read_bytes() if condition == "image" else None
    return text, png


def plan(tasks, dataset_dir, args):
    records = []
    for t in tasks:
        style = getattr(args, "prompt_style", "standard")
        prompt, png = visible_input(t, dataset_dir, args.condition, style)
        settings = {"max_output_tokens": args.max_output_tokens, "temperature": "provider_default"}
        if style != "standard":      # only added when non-default, so old run keys stay valid
            settings["prompt_style"] = style
        key = {"protocol": PROTOCOL, "provider": args.provider, "model": args.model,
               "condition": args.condition, "task_id": t["task_id"], "image_sha256": t["image_sha256"],
               "prompt_sha256": digest(prompt), "settings": settings, "repeat_id": args.repeat_id}
        rec = dict(key)
        rec.update({"run_key": digest(P.canonical(key)), "group_id": t["group_id"], "variant": t["variant"],
                    "family": t["family"], "difficulty": t["difficulty"],
                    "reference_answer": sorted(t["expected_answer"])})
        if style == "count_first":
            scene = gen.Scene.from_json(t["scene"])
            rec["reference_inventory"] = {s: dict(c) for s, c in gen.inventories(scene).items()}
            rec["orders"] = scene.orders    # visible on the cards; used only for self-consistency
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


def _append_manifest(args, planned):
    """One provenance entry per invocation in <out>.manifest.json (a resumed run adds one)."""
    from . import manifest
    path = Path(str(args.out) + ".manifest.json")
    history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    entry = manifest.build_manifest("evaluation", {**vars(args), "protocol": PROTOCOL,
                                                   "planned_requests": planned}, args.dataset)
    path.write_text(json.dumps(history + [entry], indent=2, default=str), encoding="utf-8")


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
    api_key = os.environ.get(key_name, "") if key_name else "offline-mock"
    if not api_key:
        raise SystemExit(f"{key_name} is not set. Use --dry-run for a local preview.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    _append_manifest(args, len(todo))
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
                    if rec["settings"].get("prompt_style") == "count_first":
                        status, answer, inv = parse_count_first(raw)
                        rec["parsed_inventory"] = inv
                        rec.update(score_inventory(inv, rec["reference_inventory"], rec["orders"]))
                        rec["self_consistent"] = (status == "completed" and inv is not None
                                                  and answer == rec["implied_answer"])
                    else:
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
    # One report per run file: different datasets (sample, degraded copy, sweeps) share
    # model/condition/settings and reuse group ids, so they must never be pooled.
    latest = {}
    for p in paths:
        for r in read_jsonl(p):
            latest[(Path(p).name, r["run_key"])] = (Path(p).name, r)
    groups = defaultdict(list)
    for run_file, r in latest.values():
        groups[(run_file, r["provider"], r["model"], r["condition"],
                json.dumps(r["settings"], sort_keys=True))].append(r)
    reports = []
    for (run_file, provider, model, condition, settings), recs in sorted(groups.items()):
        assessed = [r for r in recs if r["status"] not in SERVICE_FAILURES]
        def by(field):
            out = {}
            for k, v in _group(assessed, field).items():
                c = sum(x["correct"] is True for x in v)
                out[k] = {"n": len(v), "correct": c, "ci95": wilson(c, len(v))}
            return out
        per_group = defaultdict(dict)
        for r in assessed:
            per_group[r["group_id"]][r["variant"]] = r
        cf = [g for g in per_group.values() if "original" in g and "counterfactual" in g]
        inv = [g for g in per_group.values() if "original" in g and "invariant" in g]
        reports.append({
            "run_file": run_file,
            "provider": provider, "model": model, "condition": condition, "settings": json.loads(settings),
            "attempted": len(recs), "assessed": len(assessed),
            "service_failures": len(recs) - len(assessed),
            "status_counts": dict(Counter(r["status"] for r in recs)),
            "accuracy": _ratio(sum(r["correct"] is True for r in assessed), len(assessed)),
            "accuracy_ci95": wilson(sum(r["correct"] is True for r in assessed), len(assessed)),
            "by_family": by("family"), "by_variant": by("variant"),
            "counterfactual_pairs": len(cf),
            "counterfactual_both_correct": sum(all(g[v]["correct"] is True for v in ("original", "counterfactual")) for g in cf),
            "counterfactual_same_answer": sum(g["original"]["parsed_answer"] == g["counterfactual"]["parsed_answer"]
                                              and g["original"]["status"] == "completed" for g in cf),
            "invariant_pairs": len(inv),
            "invariant_both_correct": sum(all(g[v]["correct"] is True for v in ("original", "invariant")) for g in inv),
        })
    for rep_, (key, recs) in zip(reports, sorted(groups.items())):
        cf_rows = [r for r in recs if "inventory_exact" in r and r["status"] not in SERVICE_FAILURES]
        if cf_rows:
            wrong = [r for r in cf_rows if r["correct"] is not True]
            rep_["count_first"] = {
                "inventory_exact": sum(r["inventory_exact"] for r in cf_rows),
                "self_consistent": sum(bool(r.get("self_consistent")) for r in cf_rows),
                "n": len(cf_rows),
                "wrong_answers": len(wrong),
                "wrong_due_to_perception": sum(not r["inventory_exact"] for r in wrong),
                "wrong_with_correct_counts": sum(r["inventory_exact"] for r in wrong),
            }
    return {"reports": reports,
            "note": "Pair metrics need both images assessed. A changed answer is not success unless both are correct."}


def _group(rows, field):
    out = defaultdict(list)
    for r in rows:
        out[r[field]].append(r)
    return out


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n (good at small n and at 0 or n)."""
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def _ratio(a, b):
    return round(a / b, 4) if b else None
