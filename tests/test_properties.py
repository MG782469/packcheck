"""Property-based tests (Hypothesis) for the generator, oracle, verifier and scorer.

Instead of a few hand-picked cases, Hypothesis draws hundreds of random
(family, target answer, difficulty, seed) combinations and checks laws that
must hold for every one of them. Runs are derandomized, so the same examples
are drawn on every machine (Docker included) and failures are reproducible.
"""
import copy
import json
import random
from collections import Counter

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from packcheck import evaluate
from packcheck import generator as gen
from packcheck import grammar as G
from packcheck.render import render
from packcheck.verify import certify

FAST = settings(max_examples=200, deadline=None, derandomize=True, database=None,
                suppress_health_check=[HealthCheck.too_slow])
SLOW = settings(max_examples=16, deadline=None, derandomize=True, database=None,
                suppress_health_check=[HealthCheck.too_slow])

families = st.sampled_from(sorted(gen.FAMILIES))
targets = st.sampled_from(gen.ANSWER_SETS)
seeds = st.integers(min_value=0, max_value=2 ** 31 - 1)


@st.composite
def difficulties(draw):
    near_miss = draw(st.sampled_from(("twin", "other", "cross")))
    # 'cross' (never the twin) needs a second chiral pair; the generator rejects it otherwise
    pairs = 2 if near_miss == "cross" else draw(st.sampled_from((1, 2)))
    return gen.Difficulty(items_per_shipment=draw(st.integers(4, 8)), mirror_pairs=pairs,
                          rotate=draw(st.booleans()), near_miss=near_miss)


def test_impossible_cross_setting_is_rejected_loudly():
    """Found by Hypothesis: cross near-miss with one chiral pair has no valid decoy SKU.
    The generator must refuse (ValueError), never silently fall back to the twin."""
    import pytest
    with pytest.raises(ValueError, match="cross"):
        gen.make_group("mirror_box", gen.Difficulty(mirror_pairs=1, near_miss="cross"), [], random.Random(0))


def reference_answer(scene):
    """Independent restatement of the matching rule, written without the oracle."""
    out = []
    for s in G.SHIPMENTS:
        have = Counter(i.sku for i in scene.items if i.owner == s)
        want = Counter({k: v for k, v in scene.orders[s].items() if v})
        if have == want:
            out.append(s)
    return out


@FAST
@given(families, targets, difficulties(), seeds)
def test_group_laws_hold_for_any_draw(family, target, diff, seed):
    g = gen.make_group(family, diff, target, random.Random(seed))
    o, c, i = g["original"], g["counterfactual"], g["invariant"]
    # the original hits the requested answer; oracle agrees with an independent restatement
    assert gen.oracle_answer(o) == sorted(target)
    for s in (o, c, i):
        assert gen.oracle_answer(s) == reference_answer(s)
    # counterfactual: answer ALWAYS changes, yet global counts are identical
    assert gen.oracle_answer(c) != gen.oracle_answer(o)
    assert Counter(x.sku for x in c.items) == Counter(x.sku for x in o.items)
    assert Counter(x.owner for x in c.items) == Counter(x.owner for x in o.items)
    # invariant: answer NEVER changes
    assert gen.oracle_answer(i) == gen.oracle_answer(o)
    # all three share one question and one set of order cards
    assert o.orders == c.orders == i.orders
    # every SKU used is one the scene's catalog/legend shows
    assert {x.sku for s in (o, c, i) for x in s.items} <= set(o.catalog)


@FAST
@given(families, targets, difficulties(), seeds, st.randoms(use_true_random=False))
def test_answer_ignores_rotation_position_and_listing_order(family, target, diff, seed, r):
    scene = gen.make_group(family, diff, target, random.Random(seed))["original"]
    before = gen.oracle_answer(scene)
    moved = copy.deepcopy(scene)
    for item in moved.items:
        item.rotation = r.randrange(4)
        if moved.ownership == "tag":           # position is irrelevant when tags decide ownership
            item.area = r.choice(G.SHIPMENTS)
    r.shuffle(moved.items)
    assert gen.oracle_answer(moved) == before


@FAST
@given(families, targets, difficulties(), seeds, st.data())
def test_any_single_item_change_breaks_a_matching_shipment(family, target, diff, seed, data):
    scene = gen.make_group(family, diff, target, random.Random(seed))["original"]
    matched = gen.oracle_answer(scene)
    if not matched:
        return
    s = data.draw(st.sampled_from(matched))
    mine = [i for i in scene.items if i.owner == s]
    victim = data.draw(st.sampled_from(mine))
    other_skus = [k for k in G.CATALOG if k != victim.sku]
    edit = data.draw(st.sampled_from(("swap_sku", "remove", "duplicate")))
    t = copy.deepcopy(scene)
    v = next(i for i in t.items if i.item_id == victim.item_id)
    if edit == "swap_sku":                       # includes swapping to the mirror twin
        v.sku = data.draw(st.sampled_from(other_skus))
    elif edit == "remove":
        t.items.remove(v)
    else:
        t.items.append(copy.deepcopy(v))
    assert s not in gen.oracle_answer(t)


@SLOW
@given(families, targets, difficulties(), seeds)
def test_pixels_alone_recover_the_answer(family, target, diff, seed):
    """Render -> independent verifier: certified, and its answer equals the oracle's."""
    g = gen.make_group(family, diff, target, random.Random(seed))
    for scene in g.values():
        v = certify(render(scene), scene.to_json(), gen.oracle_answer(scene))
        assert v["certified"], v["reasons"]
        assert v["recovered_answer"] == gen.oracle_answer(scene)


@FAST
@given(st.text())
def test_parser_never_crashes_on_arbitrary_text(raw):
    status, answer = evaluate.parse_answer(raw)
    assert status in {"completed", "abstention", "format_error"}
    if status == "completed":
        assert answer == sorted(set(answer)) and set(answer) <= {"A", "B"}
    else:
        assert answer is None


@FAST
@given(st.lists(st.sampled_from(["A", "B", "C", "a", 1, None]), max_size=4))
def test_parser_accepts_exactly_the_valid_answers(answer):
    status, parsed = evaluate.parse_answer(json.dumps({"answer": answer}))
    valid = all(x in ("A", "B") for x in answer) and len(set(answer)) == len(answer)
    assert (status == "completed") == valid
    if valid:
        assert parsed == sorted(answer)


@FAST
@given(st.integers(0, 500), st.integers(1, 500))
def test_wilson_interval_is_a_valid_interval_around_the_rate(k, n):
    k = min(k, n)
    lo, hi = evaluate.wilson(k, n)
    assert 0.0 <= lo <= k / n + 1e-4 and k / n - 1e-4 <= hi <= 1.0
