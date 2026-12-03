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
