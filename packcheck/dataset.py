"""Build a certified PackCheck dataset from a seed.

Every image is certified by the independent pixel verifier before it is kept.
If any variant of a group fails certification the whole group is dropped (so
pairs stay complete) and the rejection is recorded - never silently replaced.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

from . import generator as gen
from . import grammar as G
from .render import render
from .verify import certify

VARIANTS = ("original", "counterfactual", "invariant")


def difficulty_grid(rng, family):
    mode = gen.FAMILIES[family][0]
    return gen.Difficulty(
        items_per_shipment=rng.choice((4, 6, 8)),
        mirror_pairs=rng.choice((1, 2)) if mode == "mirror" else 1,
        rotate=True,
        near_miss=rng.choice(("twin", "other")) if mode == "mirror" else "other",
    )


def _build_group(job):
    """Generate, render and certify one group. Pure function of its job tuple, so
    groups can run in any process in any order and still give identical bytes."""
    out, g, family, target, group_seed, items, fixed = job
    out = Path(out)
    grng = random.Random(group_seed)
    diff = difficulty_grid(grng, family)
    if items:
        diff.items_per_shipment = items
    for k, v in (fixed or {}).items():
        setattr(diff, k, v)
    scenes = gen.make_group(family, diff, target, grng)
    group_id = f"g{g:04d}"
    group_tasks, ok = [], True
    for variant in VARIANTS:
        scene = scenes[variant]
        task_id = f"{group_id}-{variant[:2]}"
        image_rel = f"images/{task_id}.png"
        im = render(scene)
        im.save(out / image_rel, format="PNG", optimize=True)
        png = (out / image_rel).read_bytes()
        answer = gen.oracle_answer(scene)
        verdict = certify(out / image_rel, scene.to_json(), answer)
        task = {
            "task_id": task_id, "group_id": group_id, "variant": variant, "family": family,
            "difficulty": asdict(diff), "group_seed": group_seed,
            "grammar_version": G.GRAMMAR_VERSION,
            "question": gen.question_for(family), "facts_text": gen.facts_text(scene),
            "image": image_rel, "image_sha256": hashlib.sha256(png).hexdigest(),
            "expected_answer": answer, "scene": scene.to_json(),
            "certification": {"certified": verdict["certified"], "reasons": verdict["reasons"],
                              "recovered_answer": verdict["recovered_answer"]},
        }
        group_tasks.append(task)
        ok &= verdict["certified"]
    if ok:
        return group_tasks, None
    for t in group_tasks:
        (out / t["image"]).unlink(missing_ok=True)
    return [], {"group_id": group_id, "family": family,
                "reasons": {t["variant"]: t["certification"]["reasons"] for t in group_tasks}}


def build(out_dir, groups=24, seed=0, families=None, items=None, fixed=None, workers=1):
    """fixed: optional dict of Difficulty fields held constant for every group (controlled sweeps).
    workers > 1 renders and certifies groups in parallel processes; output is byte-identical."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose a new output folder")
    (out / "images").mkdir(parents=True, exist_ok=True)
    families = list(families or gen.FAMILIES)
    rng = random.Random(seed)
    # All randomness that links groups is drawn here, in order, before any work starts.
    jobs = [(str(out), g, families[g % len(families)],
             gen.ANSWER_SETS[(g // len(families)) % 4],      # balanced originals per family
             rng.randrange(2 ** 31), items, fixed) for g in range(groups)]
    if workers > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        # spawn, not fork: fork from a process with threads can deadlock on Linux
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(_build_group, jobs, chunksize=1))
    else:
        results = [_build_group(j) for j in jobs]
    tasks = [t for group_tasks, _ in results for t in group_tasks]
    rejected = [r for _, r in results if r]
    with (out / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    report = {
        "seed": seed, "fixed_difficulty": fixed or {}, "groups_requested": groups, "groups_certified": len(tasks) // 3,
        "groups_rejected": len(rejected), "images_certified": len(tasks), "rejected": rejected,
        "grammar_version": G.GRAMMAR_VERSION,
        "answer_distribution_originals": _dist([t for t in tasks if t["variant"] == "original"]),
        "families": {f: sum(t["family"] == f for t in tasks) for f in families},
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    from . import manifest
    manifest.write(out / "manifest.json", "dataset",
                   {"groups": groups, "seed": seed, "families": families, "items": items,
                    "fixed": fixed or {}, "workers": workers}, dataset_dir=out)
    return report


def _dist(tasks):
    from collections import Counter
    return {"+".join(k) or "none": v for k, v in Counter(tuple(t["expected_answer"]) for t in tasks).items()}


def load_tasks(dataset_dir):
    path = Path(dataset_dir) / "tasks.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def recertify(dataset_dir):
    """Re-run the pixel verifier and hash checks on an existing dataset (e.g. on a judge's machine)."""
    root = Path(dataset_dir)
    results = []
    for t in load_tasks(root):
        png = (root / t["image"]).read_bytes()
        verdict = certify(root / t["image"], t["scene"], t["expected_answer"])
        results.append({"task_id": t["task_id"],
                        "hash_ok": hashlib.sha256(png).hexdigest() == t["image_sha256"],
                        "certified": verdict["certified"], "reasons": verdict["reasons"]})
    return {"tasks": len(results), "hash_ok": sum(r["hash_ok"] for r in results),
            "certified": sum(r["certified"] for r in results),
            "failures": [r for r in results if not (r["hash_ok"] and r["certified"])]}
