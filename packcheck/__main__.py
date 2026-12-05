"""PackCheck command line.

  python -m packcheck generate  --out data/sample --groups 24 --seed 7
  python -m packcheck recertify --dataset data/sample
  python -m packcheck faults    --per-class 12 --seed 0 --out evidence/faults.json
  python -m packcheck evaluate  --dataset data/sample --provider gemini --model gemini-3.5-flash-lite --condition image --out runs/x.jsonl
  python -m packcheck summarize runs/*.jsonl
  python -m packcheck list-models --provider openrouter
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

from . import dataset, evaluate, faults, human, perturb
from . import providers as P
from .generator import FAMILIES


def _dump(obj, out=None):
    text = json.dumps(obj, indent=2)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text, encoding="utf-8")
    print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="packcheck", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate and certify a dataset")
    g.add_argument("--out", required=True)
    g.add_argument("--groups", type=int, default=24)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--families", help="comma list; default all: " + ",".join(FAMILIES))
    g.add_argument("--items", type=int, help="force items per shipment (4-8)")
    g.add_argument("--near-miss", choices=("twin", "other", "cross"), help="hold the near-miss type fixed")
    g.add_argument("--mirror-pairs", type=int, choices=(1, 2), help="hold the number of chiral pairs fixed")
    g.add_argument("--workers", type=int, default=1, help="parallel processes (output is byte-identical)")

    r = sub.add_parser("recertify", help="re-run hash + pixel certification on a dataset")
    r.add_argument("--dataset", required=True)
    r.add_argument("--out")

    f = sub.add_parser("faults", help="planted-fault mutation suite for the certification gate")
    f.add_argument("--per-class", type=int, default=12)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out")

    e = sub.add_parser("evaluate", help="run a model on a dataset")
    e.add_argument("--dataset", required=True)
    e.add_argument("--provider", required=True, choices=sorted(P.KEY_NAMES))
    e.add_argument("--model", required=True)
    e.add_argument("--condition", default="image", choices=("image", "facts", "no_image"))
    e.add_argument("--prompt-style", default="standard", choices=evaluate.PROMPT_STYLES,
                   help="count_first also asks for per-shipment SKU counts (splits perception vs reasoning errors)")
    e.add_argument("--out", required=True)
    e.add_argument("--tasks", help="comma list of task ids")
    e.add_argument("--families", help="comma list of families")
    e.add_argument("--max-requests", type=int, default=10 ** 6)
    e.add_argument("--max-output-tokens", type=int, default=4096)
    e.add_argument("--timeout", type=float, default=300)
    e.add_argument("--service-retries", type=int, default=3)
    e.add_argument("--repeat-id", type=int, default=0)
    e.add_argument("--retry-errors", action="store_true", help="re-run rows that ended in a service failure")
    e.add_argument("--dry-run", action="store_true")

    s = sub.add_parser("summarize", help="summarize one or more run files")
    s.add_argument("runs", nargs="+")
    s.add_argument("--out")

    pd = sub.add_parser("degrade", help="label-preserving blur/noise/JPEG copy of a dataset, re-certified")
    pd.add_argument("--dataset", required=True)
    pd.add_argument("--out", required=True)
    pd.add_argument("--level", default="light", choices=sorted(perturb.LEVELS))
    pd.add_argument("--seed", type=int, default=0)

    pr = sub.add_parser("recertify-degraded", help="re-run palette-restore + pixel certification on a degraded dataset")
    pr.add_argument("--dataset", required=True)

    hs = sub.add_parser("human-sheet", help="self-contained HTML answer sheet for human raters (no answers inside)")
    hs.add_argument("--dataset", required=True)
    hs.add_argument("--out", required=True)
    hs.add_argument("--n", type=int, default=24)
    hs.add_argument("--seed", type=int, default=0)

    hc = sub.add_parser("human-score", help="grade human answer JSON files")
    hc.add_argument("--dataset", required=True)
    hc.add_argument("answers", nargs="+")
    hc.add_argument("--out")

    ga = sub.add_parser("gallery", help="HTML viewer: every task, true answer vs each model")
    ga.add_argument("--dataset", required=True)
    ga.add_argument("--out", required=True)
    ga.add_argument("runs", nargs="+")

    m = sub.add_parser("list-models", help="list vision models for a provider")
    m.add_argument("--provider", required=True, choices=sorted(P.MODEL_LIST_URLS))

    a = ap.parse_args(argv)
    if a.cmd == "generate":
        fams = a.families.split(",") if a.families else None
        fixed = {k: v for k, v in (("near_miss", a.near_miss), ("mirror_pairs", a.mirror_pairs)) if v}
        _dump(dataset.build(a.out, a.groups, a.seed, fams, a.items, fixed, a.workers))
    elif a.cmd == "recertify":
        res = dataset.recertify(a.dataset)
        _dump(res, a.out)
        return 0 if not res["failures"] else 1
    elif a.cmd == "faults":
        res = faults.run_fault_suite(a.per_class, a.seed)
        _dump(res, a.out) if a.out else _dump({k: res[k] for k in ("summary", "total_planted", "total_detected")})
        return 0 if res["total_planted"] == res["total_detected"] else 1
    elif a.cmd == "evaluate":
        _dump(evaluate.run(a))
    elif a.cmd == "summarize":
        paths = [p for pat in a.runs for p in (glob.glob(pat) or [pat])]
        _dump(evaluate.summarize(paths), a.out)
    elif a.cmd == "degrade":
        _dump(perturb.build(a.dataset, a.out, a.level, a.seed))
    elif a.cmd == "recertify-degraded":
        res = perturb.recertify(a.dataset)
        _dump(res)
        return 0 if not res["failures"] else 1
    elif a.cmd == "human-sheet":
        _dump(human.make_sheet(a.dataset, a.out, a.n, a.seed))
    elif a.cmd == "human-score":
        paths = [p for pat in a.answers for p in (glob.glob(pat) or [pat])]
        _dump(human.score(a.dataset, paths), a.out)
    elif a.cmd == "gallery":
        paths = [p for pat in a.runs for p in (glob.glob(pat) or [pat])]
        _dump(human.make_gallery(a.dataset, paths, a.out))
    elif a.cmd == "list-models":
        key = os.environ.get(P.KEY_NAMES[a.provider], "")
        if not key:
            raise SystemExit(f"{P.KEY_NAMES[a.provider]} is not set.")
        print("\n".join(P.list_models(a.provider, key)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
