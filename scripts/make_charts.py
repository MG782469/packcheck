"""Render slide charts from evidence/eval_summary.json -> evidence/charts/*.png.

Re-run after new model runs:  python -m packcheck summarize runs/*.jsonl --out evidence/eval_summary.json
                              (one report per run file; charts pick reports by file name)
                              python scripts/make_charts.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence" / "charts"
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
ACCENT, MUTED = "#257de0", "#b8c4cf"   # one accent series; comparison bars recede

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRID,
                     "axes.labelcolor": TEXT2, "xtick.color": TEXT, "ytick.color": TEXT2})


def report(reports, run_file):
    for r in reports:
        if r.get("run_file") == run_file:
            return r
    raise KeyError(run_file)


def bar_chart(path, labels, values, notes, colors, title, subtitle, cis=None):
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    xs = range(len(labels))
    ax.bar(xs, values, width=0.5, color=colors, zorder=3)
    cis = cis or [None] * len(values)
    for x, v, n, ci in zip(xs, values, notes, cis):
        top = v
        if ci:  # 95% Wilson interval as a thin whisker
            lo, hi = ci[0] * 100, ci[1] * 100
            ax.plot([x, x], [lo, hi], color=TEXT2, linewidth=1.5, zorder=4, solid_capstyle="butt")
            ax.plot([x - 0.06, x + 0.06], [lo, lo], color=TEXT2, linewidth=1.5, zorder=4)
            ax.plot([x - 0.06, x + 0.06], [hi, hi], color=TEXT2, linewidth=1.5, zorder=4)
            top = hi
        ax.text(x, top + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=16, fontweight="bold", color=TEXT)
        ax.text(x, -16, n, ha="center", va="top", fontsize=10.5, color=TEXT2)
    ax.set_xticks(list(xs), labels, fontsize=13)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.text(0.06, 0.95, title, fontsize=16, fontweight="bold", color=TEXT, va="top")
    fig.text(0.06, 0.885, subtitle, fontsize=11, color=TEXT2, va="top")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.19)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main():
    reports = json.loads((ROOT / "evidence" / "eval_summary.json").read_text())["reports"]
    OUT.mkdir(parents=True, exist_ok=True)

    conds = [("image", "Image"), ("facts", "Text facts"), ("noimage", "No image")]
    rs = [report(reports, f"flashlite-{c}.jsonl") for c, _ in conds]
    bar_chart(OUT / "perception_gap.png",
              [lbl for _, lbl in conds], [r["accuracy"] * 100 for r in rs],
              [f"{sum(v['correct'] for v in r['by_family'].values())}/{r['assessed']} tasks · "
               f"pairs {r['counterfactual_both_correct']}/{r['counterfactual_pairs']}" for r in rs],
              [ACCENT, MUTED, MUTED],
              "From pixels, flash-lite does no better than guessing",
              "gemini-3.5-flash-lite accuracy on 96 certified PackCheck tasks · whiskers: 95% CI",
              [r["accuracy_ci95"] for r in rs])

    nem = report(reports, "nemotron-image.jsonl")
    fams = [("basic_box", "Basic · box"), ("basic_tag", "Basic · tag"),
            ("mirror_box", "Mirror · box"), ("mirror_tag", "Mirror · tag")]
    vals = [100 * nem["by_family"][f]["correct"] / nem["by_family"][f]["n"] for f, _ in fams]
    bar_chart(OUT / "mirror_knob.png",
              [lbl for _, lbl in fams], vals,
              [f"{nem['by_family'][f]['correct']}/{nem['by_family'][f]['n']}" for f, _ in fams],
              [MUTED, MUTED, ACCENT, ACCENT],
              "Mirror-image parts break a reasoning VLM",
              f"nemotron-3.5-super-vl, image, 16k token budget · {nem['assessed']} tasks · whiskers: 95% CI",
              [nem["by_family"][f]["ci95"] for f, _ in fams])
    # Controlled sweep: same seed, family and density; only the decoy part differs.
    # Compared on the task ids assessed in BOTH runs (the cross run is quota-limited).
    import sys
    sys.path.insert(0, str(ROOT))
    from packcheck.evaluate import read_jsonl, wilson, SERVICE_FAILURES

    def assessed(name):
        latest = {}
        for r in read_jsonl(ROOT / "runs" / name):
            latest[r["run_key"]] = r
        return {r["task_id"]: r for r in latest.values() if r["status"] not in SERVICE_FAILURES}
    twin, cross = assessed("sweep-nearmiss-twin-nemotron.jsonl"), assessed("sweep-nearmiss-cross-nemotron.jsonl")
    ids = sorted(set(twin) & set(cross))
    ks = [sum(bool(d[i]["correct"]) for i in ids) for d in (twin, cross)]
    bar_chart(OUT / "nearmiss_knob.png",
              ["Mirror-twin decoy", "Different-shape decoy"], [100 * k / len(ids) for k in ks],
              [f"{k}/{len(ids)}" for k in ks], [ACCENT, MUTED],
              "Swap in the mirror twin and accuracy collapses",
              f"nemotron · controlled sweep (mirror_box, 6 items) · same {len(ids)} task slots · 95% CI",
              [wilson(k, len(ids)) for k in ks])
    print("wrote", *sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
