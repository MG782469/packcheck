"""Human baseline + failure gallery.

  sheet   -> one self-contained HTML file (images embedded, NO answers inside) that a
             rater opens offline, answers, and downloads a JSON of their answers.
  score   -> grades one or more answer JSON files against the dataset.
  gallery -> an HTML viewer of every task with the true answer and each model's answer
             (references images by relative path; meant to live inside the repo).
"""
from __future__ import annotations

import base64
import hashlib
import html
import json
import random
from collections import defaultdict
from pathlib import Path

from .dataset import load_tasks
from .evaluate import read_jsonl, wilson

_CSS = """
:root{--bg:#f5f8fa;--card:#fff;--ink:#17354b;--muted:#546d7c;--line:#d5e0e6;--accent:#257de0;--good:#008a17;--bad:#c62828}
*{box-sizing:border-box}body{margin:0;font:16px/1.45 system-ui,Segoe UI,sans-serif;background:var(--bg);color:var(--ink)}
main{max-width:1180px;margin:0 auto;padding:20px}h1{font-size:22px;margin:0 0 6px}p{margin:6px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:12px 0}
img{width:100%;height:auto;border:1px solid var(--line);border-radius:6px;display:block}
button{font:inherit;font-weight:600;padding:12px 22px;border-radius:8px;border:2px solid var(--ink);background:#fff;color:var(--ink);cursor:pointer;min-width:120px}
button:hover,button:focus-visible{background:var(--ink);color:#fff;outline:none}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}.muted{color:var(--muted)}
input{font:inherit;padding:10px;border:1px solid var(--line);border-radius:8px;min-width:260px}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;font-size:14px}
.ok{color:var(--good);font-weight:600}.no{color:var(--bad);font-weight:600}
select{font:inherit;padding:8px;border-radius:8px;border:1px solid var(--line)}
"""

ANSWERS = (("Neither", []), ("Only A", ["A"]), ("Only B", ["B"]), ("Both A and B", ["A", "B"]))


def _pick(tasks, n, seed):
    """One task per group (raters never see two variants of the same scene), balanced over families."""
    rng = random.Random(seed)
    by_family = defaultdict(list)
    for gid in sorted({t["group_id"] for t in tasks}):
        group = [t for t in tasks if t["group_id"] == gid]
        by_family[group[0]["family"]].append(rng.choice(group))
    fams = sorted(by_family)
    for f in fams:
        rng.shuffle(by_family[f])
    picked, i = [], 0
    while len(picked) < n and any(by_family.values()):
        f = fams[i % len(fams)]
        if by_family[f]:
            picked.append(by_family[f].pop())
        i += 1
    rng.shuffle(picked)
    return picked


def make_sheet(dataset_dir, out_html, n=24, seed=0):
    root = Path(dataset_dir)
    picked = _pick(load_tasks(root), n, seed)
    items = []
    for t in picked:
        png = (root / t["image"]).read_bytes()
        items.append({"task_id": t["task_id"], "sha": t["image_sha256"][:16],
                      "rule": t["question"].split("Which shipments")[0].strip(),
                      "img": "data:image/png;base64," + base64.b64encode(png).decode("ascii")})
    sheet_id = hashlib.sha256("|".join(i["task_id"] for i in items).encode()).hexdigest()[:12]
    data = json.dumps({"sheet_id": sheet_id, "dataset": root.name, "items": items})
    buttons = "".join(f'<button data-a=\'{json.dumps(a)}\'>{html.escape(lbl)}</button>' for lbl, a in ANSWERS)
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>PackCheck human baseline</title>
<style>{_CSS}
#task{{padding-bottom:0}}#bar{{position:sticky;bottom:0;background:var(--card);border-top:1px solid var(--line);padding:10px 0 12px;margin-top:10px}}
#btns{{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}}#btns button{{min-width:0;padding:12px 6px}}
@media (max-width:640px){{main{{padding:8px}}.card{{padding:10px}}#btns{{grid-template-columns:repeat(2,1fr)}}h1{{font-size:19px}}}}
textarea{{width:100%;height:120px;font:12px/1.3 ui-monospace,Consolas,monospace;border:1px solid var(--line);border-radius:8px;padding:8px}}
.small{{font-size:13px}}#back{{min-width:0;padding:6px 12px;font-size:14px;border-width:1px}}
</style></head><body><main>
<div id="intro" class="card"><h1>PackCheck: human baseline</h1>
<p>You will see {len(items)} warehouse images. For each one, decide <b>which shipments exactly match their order cards</b>:
every part in the right quantity, nothing missing and nothing extra.</p>
<p class="muted">Rotating a part keeps its SKU, but a mirror image is a different SKU. When the question says so, the A/B tag under each part
decides who owns it, not where it sits. Work at a normal pace and do not use any tools. Takes about 10 minutes.</p>
<p class="muted small">On a phone: open this file in Chrome or Safari, not inside WhatsApp's preview.</p>
<div class="row"><input id="name" placeholder="Your name or initials" aria-label="Your name"><button id="start">Start</button></div></div>
<div id="task" class="card" hidden><div class="row" style="justify-content:space-between"><b id="count"></b><button id="back" type="button">&larr; Back</button></div>
<p class="muted small" id="rule"></p><img id="img" alt="PackCheck task image">
<div id="bar"><p style="margin:0 0 8px"><b>Which shipments exactly match their orders?</b></p><div id="btns">{buttons}</div></div></div>
<div id="done" class="card" hidden><h1>Done. Thank you!</h1>
<p>Send your answers back in <b>either</b> way:</p>
<div class="row"><button id="dl">Download answers file</button><button id="cp">Copy answers</button><span id="msg" class="muted"></span></div>
<p class="muted small">If the download does not work (common on phones), tap <b>Copy answers</b> and paste the text into WhatsApp or email.</p>
<textarea id="txt" readonly aria-label="Your answers"></textarea></div>
</main><script>
const D={data};let i=0,t0=0,out=[],rater="";
const $=id=>document.getElementById(id);
function show(){{const it=D.items[i];$("count").textContent=`Image ${{i+1}} of ${{D.items.length}}`;
$("rule").textContent=it.rule;$("img").src=it.img;$("back").hidden=i===0;t0=performance.now();window.scrollTo(0,0);}}
function result(){{return JSON.stringify({{rater,sheet_id:D.sheet_id,dataset:D.dataset,answers:out}});}}
$("start").onclick=()=>{{rater=$("name").value.trim()||"anonymous";$("intro").hidden=true;$("task").hidden=false;show();}};
$("back").onclick=()=>{{if(i>0){{i--;out.pop();show();}}}};
document.querySelectorAll("#btns button").forEach(b=>b.onclick=()=>{{const it=D.items[i];
out.push({{task_id:it.task_id,image_sha256_prefix:it.sha,answer:JSON.parse(b.dataset.a),seconds:+((performance.now()-t0)/1000).toFixed(1)}});
i++;if(i<D.items.length)show();else{{$("task").hidden=true;$("done").hidden=false;$("txt").value=result();window.scrollTo(0,0);}}}});
$("dl").onclick=()=>{{try{{const blob=new Blob([result()],{{type:"application/json"}});const a=document.createElement("a");
a.href=URL.createObjectURL(blob);a.download=`packcheck_human_${{rater.replace(/[^A-Za-z0-9]+/g,"_")}}.json`;document.body.appendChild(a);a.click();
setTimeout(()=>{{URL.revokeObjectURL(a.href);a.remove();}},2000);$("msg").textContent="Downloaded (check your Downloads folder).";}}
catch(e){{$("msg").textContent="Download blocked: use Copy answers.";}}}};
$("cp").onclick=async()=>{{const t=$("txt");try{{await navigator.clipboard.writeText(t.value);}}catch(e){{t.focus();t.select();document.execCommand("copy");}}
$("msg").textContent="Copied. Paste it into WhatsApp or email.";}};
</script></body></html>"""
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    Path(out_html).write_text(page, encoding="utf-8")
    return {"sheet": str(out_html), "sheet_id": sheet_id, "tasks": len(items),
            "families": dict(sorted({f: sum(t["family"] == f for t in picked) for f in {t["family"] for t in picked}}.items()))}


def score(dataset_dir, answer_files):
    tasks = {t["task_id"]: t for t in load_tasks(dataset_dir)}
    raters, pooled = [], []
    for f in answer_files:
        raw = Path(f).read_text(encoding="utf-8-sig")
        d = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])   # also accepts pasted text around the JSON
        rows = []
        for a in d["answers"]:
            t = tasks[a["task_id"]]
            if not t["image_sha256"].startswith(a["image_sha256_prefix"]):
                raise ValueError(f"{f}: image hash mismatch for {a['task_id']} (different dataset?)")
            rows.append({"task_id": a["task_id"], "family": t["family"], "seconds": a["seconds"],
                         "correct": sorted(a["answer"]) == sorted(t["expected_answer"])})
        pooled.extend(rows)
        k = sum(r["correct"] for r in rows)
        secs = sorted(r["seconds"] for r in rows)
        raters.append({"rater": d.get("rater"), "n": len(rows), "correct": k, "accuracy_ci95": wilson(k, len(rows)),
                       "median_seconds": secs[len(secs) // 2] if secs else None})
    fam = defaultdict(list)
    for r in pooled:
        fam[r["family"]].append(r["correct"])
    k = sum(r["correct"] for r in pooled)
    return {"raters": raters, "pooled": {"n": len(pooled), "correct": k, "accuracy_ci95": wilson(k, len(pooled))},
            "by_family": {f: {"n": len(v), "correct": sum(v), "ci95": wilson(sum(v), len(v))} for f, v in sorted(fam.items())}}


def _fmt(a):
    if a is None:
        return "no answer"
    return "neither" if a == [] else "+".join(a)


def make_gallery(dataset_dir, run_files, out_html):
    """Every task with truth vs each model's answer; filter to failures. Images by relative path."""
    root = Path(dataset_dir).resolve()
    out = Path(out_html).resolve()
    tasks = load_tasks(root)
    models = {}
    for f in run_files:
        latest = {r["run_key"]: r for r in read_jsonl(f)}
        for r in latest.values():
            name = f"{r['model'].split('/')[-1].replace(':free', '')} · {r['condition']}"
            style = (r.get("settings") or {}).get("prompt_style")
            if style:
                name += f" · {style.replace('_', '-')}"
            models.setdefault(name, {})[r["task_id"]] = r.get("parsed_answer") if r["status"] == "completed" else None
    names = sorted(models)
    import os
    rows = []
    for t in tasks:
        img = os.path.relpath(root / t["image"], out.parent).replace("\\", "/")
        truth = sorted(t["expected_answer"])
        cells, wrong = [], 0
        for m in names:
            a = models[m].get(t["task_id"], "—")
            if a == "—":
                cells.append('<td class="muted">—</td>')
                continue
            ok = a is not None and sorted(a) == truth
            wrong += not ok
            cells.append(f'<td class="{"ok" if ok else "no"}">{"✓" if ok else "✗"} {html.escape(_fmt(a))}</td>')
        rows.append(f'<div class="card" data-family="{t["family"]}" data-wrong="{wrong}">'
                    f'<div class="row" style="justify-content:space-between"><b>{t["task_id"]} · {t["family"]} · {t["variant"]}</b>'
                    f'<span>true answer: <b>{_fmt(truth)}</b></span></div>'
                    f'<img loading="lazy" src="{html.escape(img)}" alt="{t["task_id"]}">'
                    f'<table><tr>{"".join(f"<th>{html.escape(m)}</th>" for m in names)}</tr><tr>{"".join(cells)}</tr></table></div>')
    fams = sorted({t["family"] for t in tasks})
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PackCheck failure gallery</title><style>{_CSS}</style></head><body><main>
<h1>PackCheck: task gallery</h1><p class="muted">{len(tasks)} certified tasks from <code>{html.escape(root.name)}</code>. ✓/✗ is each model's answer vs the true answer.</p>
<div class="row card"><label>Family <select id="fam"><option value="">all</option>{"".join(f"<option>{f}</option>" for f in fams)}</select></label>
<label><input type="checkbox" id="fail" style="min-width:0"> only tasks some model got wrong</label><span id="n" class="muted"></span></div>
{"".join(rows)}
</main><script>
const f=document.getElementById("fam"),x=document.getElementById("fail"),n=document.getElementById("n");
function apply(){{let c=0;document.querySelectorAll("[data-family]").forEach(el=>{{const s=(!f.value||el.dataset.family===f.value)&&(!x.checked||+el.dataset.wrong>0);el.hidden=!s;c+=s;}});n.textContent=c+" shown";}}
f.onchange=x.onchange=apply;apply();
</script></body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return {"gallery": str(out), "tasks": len(tasks), "models": names}
