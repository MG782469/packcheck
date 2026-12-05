import json
import random
from types import SimpleNamespace

import pytest

from packcheck import dataset, evaluate, faults
from packcheck import generator as gen
from packcheck import grammar as G
from packcheck.render import render
from packcheck.verify import certify


def test_chiral_twins_are_mirror_not_rotation():
    for a, b in G.CHIRAL_PAIRS:
        ca, cb = G.CATALOG[a]["cells"], G.CATALOG[b]["cells"]
        assert G.canonical_cells(G.mirror_cells(ca)) == G.canonical_cells(cb)
        assert G.canonical_cells(ca) != G.canonical_cells(cb)
        assert G.sku_signature(a) != G.sku_signature(b)


@pytest.mark.parametrize("family", list(gen.FAMILIES))
@pytest.mark.parametrize("target", gen.ANSWER_SETS)
def test_group_invariants(family, target):
    rng = random.Random(hash((family, tuple(target))) & 0xFFFF)
    scenes = gen.make_group(family, gen.Difficulty(), target, rng)
    o, c, i = scenes["original"], scenes["counterfactual"], scenes["invariant"]
    assert gen.oracle_answer(o) == sorted(target)
    assert gen.oracle_answer(c) != gen.oracle_answer(o)
    assert gen.oracle_answer(i) == gen.oracle_answer(o)
    # global item multiset identical across the counterfactual pair
    assert sorted(x.sku for x in o.items) == sorted(x.sku for x in c.items)


@pytest.mark.parametrize("family", list(gen.FAMILIES))
def test_clean_images_certify(family):
    rng = random.Random(3)
    scenes = gen.make_group(family, gen.Difficulty(items_per_shipment=8, mirror_pairs=2), ["A"], rng)
    for s in scenes.values():
        v = certify(render(s), s.to_json(), gen.oracle_answer(s))
        assert v["certified"], v["reasons"]


def test_every_fault_class_detected():
    res = faults.run_fault_suite(per_class=4, seed=11)
    assert res["total_planted"] == len(faults.FAULT_CLASSES) * 4
    assert res["total_detected"] == res["total_planted"], [r for r in res["rows"] if not r["detected"]]


@pytest.mark.parametrize("raw,status,answer", [
    ('{"answer": ["B", "A"]}', "completed", ["A", "B"]),
    ('{"answer": []}', "completed", []),
    ('{"answer": null}', "abstention", None),
    ('```json\n{"answer": ["A"]}\n```', "format_error", None),
    ('{"answer": ["A"], "why": "x"}', "format_error", None),
    ('{"answer": ["A", "A"]}', "format_error", None),
    ('{"answer": "A"}', "format_error", None),
    ('{"answer": ["a"]}', "format_error", None),
    ('{"answer": ["A"], "answer": ["B"]}', "format_error", None),
    ('The answer is A', "format_error", None),
])
def test_strict_parser(raw, status, answer):
    assert evaluate.parse_answer(raw) == (status, answer)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    out = tmp_path_factory.mktemp("ds") / "d"
    rep = dataset.build(out, groups=4, seed=5)
    return out, rep


def test_build_and_recertify(tiny):
    out, rep = tiny
    assert rep["groups_certified"] == 4 and rep["groups_rejected"] == 0
    rc = dataset.recertify(out)
    assert rc["tasks"] == 12 and rc["certified"] == 12 and rc["hash_ok"] == 12


def test_tampered_image_fails_recertify(tiny, tmp_path):
    import shutil
    out, _ = tiny
    copy = tmp_path / "copy"
    shutil.copytree(out, copy)
    t = dataset.load_tasks(copy)[0]
    from PIL import Image, ImageDraw
    im = Image.open(copy / t["image"]).convert("RGB")
    ImageDraw.Draw(im).rectangle((60, 420, 660, 900), fill=G.hex_rgb(G.WHITE))
    im.save(copy / t["image"])
    rc = dataset.recertify(copy)
    assert rc["failures"] and rc["failures"][0]["task_id"] == t["task_id"]


@pytest.mark.parametrize("condition", ["image", "facts", "no_image"])
def test_payload_never_leaks_answer(tiny, condition):
    out, _ = tiny
    args = SimpleNamespace(provider="openrouter", model="m", condition=condition,
                           max_output_tokens=64, repeat_id=0)
    tasks = dataset.load_tasks(out)
    for rec, payload in evaluate.plan(tasks, out, args):
        text = json.dumps(payload)
        for leak in ("expected_answer", "\"owner\"", "item_id", "group_seed", "certification"):
            assert leak not in text, leak
        has_image = "image_url" in text
        assert has_image == (condition == "image")


def test_summary_pair_metrics():
    rows = []
    for gid, (o, c) in {"g0": (True, True), "g1": (True, False)}.items():
        for v, ok in (("original", o), ("counterfactual", c)):
            rows.append({"run_key": gid + v, "provider": "p", "model": "m", "condition": "image",
                         "settings": {}, "status": "completed", "correct": ok, "group_id": gid,
                         "variant": v, "family": "basic_box", "parsed_answer": ["A"]})
    import tempfile, os
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        f.write("\n".join(json.dumps(r) for r in rows))
    try:
        rep = evaluate.summarize([f.name])["reports"][0]
    finally:
        os.unlink(f.name)
    assert rep["counterfactual_pairs"] == 2 and rep["counterfactual_both_correct"] == 1
    assert rep["counterfactual_same_answer"] == 2


def test_hard_deadline_on_trickling_server():
    """A server that keeps the socket alive but never finishes must not hang the run."""
    import http.server, threading, time
    from packcheck import providers as P

    class Trickle(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            for _ in range(20):          # one byte every 0.5 s: each read beats the socket timeout
                self.wfile.write(b" ")
                self.wfile.flush()
                time.sleep(0.5)

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Trickle)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    old = P.ENDPOINTS["openrouter"]
    P.ENDPOINTS["openrouter"] = f"http://127.0.0.1:{srv.server_address[1]}/"
    try:
        t0 = time.perf_counter()
        with pytest.raises(TimeoutError):
            P.call("openrouter", "m", {"x": 1}, "k", timeout=1.5)
        assert time.perf_counter() - t0 < 3
    finally:
        P.ENDPOINTS["openrouter"] = old
        srv.shutdown()


def test_wilson_interval():
    lo, hi = evaluate.wilson(24, 24)
    assert hi == 1.0 and 0.85 < lo < 0.87
    lo, hi = evaluate.wilson(0, 10)
    assert lo == 0.0 and hi < 0.31
    assert evaluate.wilson(0, 0) is None


def test_count_first_splits_perception_from_reasoning():
    ref = {"A": {"H": 2, "K": 1}, "B": {"K": 3}}
    orders = {"A": {"H": 2, "K": 1}, "B": {"H": 1, "K": 2}}
    # correct counts, correct answer
    raw = '{"inventory": {"A": {"SKU H": 2, "k": 1}, "B": {"H": 0, "K": 3}}, "answer": ["A"]}'
    st, ans, inv = evaluate.parse_count_first(raw)
    assert st == "completed" and ans == ["A"]
    sc = evaluate.score_inventory(inv, ref, orders)
    assert sc["inventory_exact"] and sc["implied_answer"] == ["A"]
    # mirror misread (K seen as H): perception error, answer follows its own counts
    raw = '{"inventory": {"A": {"H": 2, "K": 1}, "B": {"H": 1, "K": 2}}, "answer": ["A", "B"]}'
    st, ans, inv = evaluate.parse_count_first(raw)
    sc = evaluate.score_inventory(inv, ref, orders)
    assert not sc["inventory_exact"] and sc["implied_answer"] == ans
    # bad shapes are format errors / unusable inventories
    assert evaluate.parse_count_first('{"answer": ["A"]}')[0] == "format_error"
    assert evaluate.parse_count_first('{"inventory": {"A": {"Z": 1}, "B": {}}, "answer": []}')[2] is None


def test_count_first_prompt_replaces_contract(tiny):
    out, _ = tiny
    t = dataset.load_tasks(out)[0]
    text, _ = evaluate.visible_input(t, out, "no_image", "count_first")
    assert gen.ANSWER_CONTRACT not in text and '"inventory"' in text


def test_cross_near_miss_never_uses_twin():
    rng = random.Random(4)
    for _ in range(20):
        s = gen.make_original("mirror_box", gen.Difficulty(mirror_pairs=2, near_miss="cross"), [], rng)
        inv = gen.inventories(s)
        for sh in G.SHIPMENTS:
            from collections import Counter
            order = Counter({k: v for k, v in s.orders[sh].items() if v})
            missing, extra = order - inv[sh], inv[sh] - order
            (x,), (y,) = list(missing), list(extra)
            assert G.CATALOG[x]["twin"] != y
    with pytest.raises(ValueError):
        gen.make_original("mirror_box", gen.Difficulty(mirror_pairs=1, near_miss="cross"), [], rng)


def test_human_sheet_has_no_answers_and_scores(tiny, tmp_path):
    import re
    from packcheck import human
    out, _ = tiny
    sheet = tmp_path / "s.html"
    info = human.make_sheet(out, sheet, n=4, seed=1)
    page = sheet.read_text(encoding="utf-8")
    assert info["tasks"] == 4 and "expected_answer" not in page and '"owner"' not in page
    D = json.loads(re.search(r"const D=(\{.*?\});let i=0", page, re.S).group(1))
    tasks = {t["task_id"]: t for t in dataset.load_tasks(out)}
    assert len({tasks[i["task_id"]]["group_id"] for i in D["items"]}) == 4   # one image per group
    ans = [{"task_id": i["task_id"], "image_sha256_prefix": i["sha"],
            "answer": tasks[i["task_id"]]["expected_answer"], "seconds": 3} for i in D["items"]]
    f = tmp_path / "a.json"
    f.write_text(json.dumps({"rater": "t", "answers": ans}))
    assert human.score(out, [f])["pooled"]["correct"] == 4


def test_degraded_copy_is_recertified(tiny, tmp_path):
    from PIL import Image
    from packcheck import perturb
    out, _ = tiny
    rep = perturb.build(out, tmp_path / "light", "light", seed=0)
    assert rep["images_in"] == 12
    kept = dataset.load_tasks(tmp_path / "light")
    assert len(kept) == rep["images_certified"] and len(kept) % 3 == 0     # whole groups only
    for t in kept:
        assert t["certification"]["certified"] and t["perturbation"]["level"] == "light"
        assert t["image_sha256"] != t["source_image_sha256"]
    # the raw degraded pixels are NOT clean renders: the unchanged verifier alone rejects them
    t = kept[0]
    assert not certify(Image.open(tmp_path / "light" / t["image"]), t["scene"], t["expected_answer"])["certified"]
    # degraded images are JPEG and must be sent with the right MIME type
    from packcheck import providers as P
    jpg = (tmp_path / "light" / t["image"]).read_bytes()
    assert P.request_payload("gemini", "m", "q", jpg, 8)["contents"][0]["parts"][0]["inline_data"]["mime_type"] == "image/jpeg"


def test_summary_never_pools_run_files(tmp_path):
    """Clean, degraded and sweep runs share model/settings and group ids; each file is its own report."""
    def rows(ok):
        return [{"run_key": f"{ok}-{v}", "provider": "p", "model": "m", "condition": "image",
                 "settings": {}, "status": "completed", "correct": ok, "group_id": "g0000",
                 "variant": v, "family": "basic_box", "parsed_answer": ["A"]}
                for v in ("original", "counterfactual")]
    a, b = tmp_path / "clean.jsonl", tmp_path / "light.jsonl"
    a.write_text("\n".join(json.dumps(r) for r in rows(True)))
    b.write_text("\n".join(json.dumps(r) for r in rows(False)))
    reps = {r["run_file"]: r for r in evaluate.summarize([a, b])["reports"]}
    assert set(reps) == {"clean.jsonl", "light.jsonl"}
    assert reps["clean.jsonl"]["assessed"] == 2 and reps["clean.jsonl"]["accuracy"] == 1.0
    assert reps["light.jsonl"]["counterfactual_both_correct"] == 0
