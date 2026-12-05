"""Measure sequential vs parallel dataset generation, and check the output is identical.

    python scripts/bench_generate.py --groups 32 --seed 7 --workers 1,2,4,8 --out evidence/bench_generate.json

Each configuration builds a fresh dataset in a temp folder. A run counts only if its
tasks.jsonl and every image are byte-identical to the 1-worker build. If
data/sample was built with the same seed and group count, it is compared too.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from packcheck import dataset  # noqa: E402


def tree_hash(root):
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and p.name != "manifest.json":    # manifest holds timestamps
            h.update(p.relative_to(root).as_posix().encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", default="1,2,4,8")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    results, ref = [], None
    tmp = Path(tempfile.mkdtemp(prefix="pcbench-"))
    try:
        for w in [int(x) for x in a.workers.split(",")]:
            times = []
            for r in range(a.repeats):
                out = tmp / f"w{w}-r{r}"
                t0 = time.perf_counter()
                rep = dataset.build(out, a.groups, a.seed, workers=w)
                times.append(round(time.perf_counter() - t0, 2))
                h = tree_hash(out)
                ref = ref or h
                assert h == ref, f"workers={w} output differs from the 1-worker build"
                tasks_sha = hashlib.sha256((out / "tasks.jsonl").read_bytes()).hexdigest()
                shutil.rmtree(out)
            results.append({"workers": w, "seconds": times, "best_seconds": min(times),
                            "images": rep["images_certified"], "identical_output": True})
            print(results[-1], flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    base = results[0]["best_seconds"]
    for r in results:
        r["speedup_vs_first"] = round(base / r["best_seconds"], 2)
    sample = Path(__file__).resolve().parents[1] / "data" / "sample" / "tasks.jsonl"
    report = {
        "groups": a.groups, "seed": a.seed, "repeats": a.repeats,
        "output_tree_sha256": ref, "tasks_jsonl_sha256": tasks_sha,
        "matches_data_sample": (hashlib.sha256(sample.read_bytes()).hexdigest() == tasks_sha
                                if sample.exists() else None),
        "machine": {"os": platform.platform(), "python": platform.python_version(),
                    "cpu_count": os.cpu_count(), "processor": platform.processor()},
        "results": results,
    }
    text = json.dumps(report, indent=2)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
