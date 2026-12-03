"""Planted-fault (mutation) testing of the certification gate.

Each fault renders an image that no longer matches what the generator claims
(the claimed scene/answer stay the ORIGINAL ones, i.e. a stale answer key). A
trustworthy gate must reject every one of them. Faults are applied after normal
generation, so the generator and the verifier cannot pass by sharing a clean spec.
"""
from __future__ import annotations

import copy
import random

from . import generator as gen
from . import grammar as G
from .generator import Item
from .render import render
from .verify import certify

FAULT_CLASSES = (
    "remove_item",        # an item disappears from the image
    "add_item",           # an unlisted extra item appears
    "identity_flip",      # an item becomes its mirror twin / another SKU
    "ownership_flip",     # an item moves to the other shipment / its tag flips
    "quantity_change",    # an order-card quantity digit changes
    "stale_answer",       # image is correct but the stored answer is wrong
    "overlap",            # two items overlap so one is partly hidden or merged
    "boundary_or_tag",    # box: item straddles the box border; tag: owner tag missing
)


def _free_slots(scene, area):
    used = {i.slot for i in scene.items if i.area == area}
    return [k for k in range(G.MAX_ITEMS_PER_AREA) if k not in used]


def apply_fault(kind, scene, rng):
    """Return (mutated_scene, claimed_answer) or None if not applicable to this scene."""
    m = copy.deepcopy(scene)
    answer = gen.oracle_answer(scene)
    if kind == "remove_item":
        m.items.remove(rng.choice(m.items))
    elif kind == "add_item":
        area = rng.choice(G.SHIPMENTS)
        free = _free_slots(m, area)
        if not free:
            return None
        owner = area if m.ownership == "box" else rng.choice(G.SHIPMENTS)
        m.items.append(Item("it99", rng.choice(m.catalog), owner, area, rng.choice(free)))
    elif kind == "identity_flip":
        it = rng.choice(m.items)
        twin = G.CATALOG[it.sku].get("twin")
        it.sku = twin if twin in m.catalog else rng.choice([s for s in m.catalog if s != it.sku])
    elif kind == "ownership_flip":
        it = rng.choice(m.items)
        other = "B" if it.owner == "A" else "A"
        if m.ownership == "box":
            free = _free_slots(m, other)
            if not free:
                return None
            it.area, it.slot = other, rng.choice(free)
        it.owner = other
    elif kind == "quantity_change":
        s = rng.choice(G.SHIPMENTS)
        sku = rng.choice(m.catalog)
        q = m.orders[s][sku]
        m.orders[s][sku] = q + 1 if q == 0 or rng.random() < 0.5 else q - 1
    elif kind == "stale_answer":
        answer = rng.choice([a for a in gen.ANSWER_SETS if sorted(a) != answer])
    elif kind == "overlap":
        pairs = [(i, j) for i in m.items for j in m.items
                 if i.area == j.area and j.slot == i.slot + 1 and i.slot % G.SLOT_COLS != G.SLOT_COLS - 1]
        if not pairs:
            return None
        left, _ = rng.choice(pairs)
        # >= 120 px shift guarantees pixel overlap even for the narrowest part
        # (vertical L: 48 px wide; neighbouring slot centre is 150 px away).
        left.dx = rng.choice((120, 130, 140))
    elif kind == "boundary_or_tag":
        it = rng.choice(m.items)
        if m.ownership == "box":
            x0, y0, x1, y1 = G.AREA_RECTS[it.area]
            cx, cy = G.slot_center(it.area, it.slot)
            if rng.random() < 0.5:
                it.dy = y1 - cy                      # centre on the bottom border
            else:
                it.dx = (x1 if cx > (x0 + x1) / 2 else x0) - cx  # centre on a side border
        else:
            it.tag_visible = False
    else:
        raise ValueError(kind)
    return m, answer


def run_fault_suite(per_class=10, seed=0, families=None):
    rng = random.Random(seed)
    families = families or list(gen.FAMILIES)
    rows = []
    for kind in FAULT_CLASSES:
        made = 0
        attempts = 0
        while made < per_class and attempts < per_class * 20:
            attempts += 1
            fam = families[made % len(families)]
            diff = gen.Difficulty(items_per_shipment=rng.randint(4, 8), mirror_pairs=rng.choice((1, 2)))
            scene = gen.make_original(fam, diff, rng.choice(gen.ANSWER_SETS), rng)
            res = apply_fault(kind, scene, rng)
            if res is None:
                continue
            mutated, claimed_answer = res
            verdict = certify(render(mutated), scene.to_json(), claimed_answer)
            rows.append({"fault": kind, "family": fam, "detected": not verdict["certified"],
                         "reasons": verdict["reasons"][:3]})
            made += 1
    summary = {}
    for kind in FAULT_CLASSES:
        rs = [r for r in rows if r["fault"] == kind]
        summary[kind] = {"planted": len(rs), "detected": sum(r["detected"] for r in rs)}
    return {"summary": summary, "rows": rows,
            "total_planted": len(rows), "total_detected": sum(r["detected"] for r in rows)}
