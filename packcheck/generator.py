"""Seeded scene generator, symbolic answer oracle and paired variants.

A *group* is three images that share one question:
  original        -- a valid packing scene
  counterfactual  -- two items exchange shipments (box mode) or two ownership
                     tags are exchanged (tag mode). Global inventory and items
                     per shipment are unchanged, but the correct answer changes.
  invariant       -- items are re-arranged / re-rotated without changing any
                     ownership, so the correct answer must stay the same.
"""
from __future__ import annotations

import copy
import random
from collections import Counter
from dataclasses import asdict, dataclass, field

from . import grammar as G

FAMILIES = {
    # name: (sku mode, ownership rule)
    "basic_box": ("basic", "box"),
    "basic_tag": ("basic", "tag"),
    "mirror_box": ("mirror", "box"),
    "mirror_tag": ("mirror", "tag"),
}
ANSWER_SETS = ([], ["A"], ["B"], ["A", "B"])


@dataclass
class Difficulty:
    items_per_shipment: int = 6          # 4..8
    mirror_pairs: int = 1                # 1 or 2 chiral pairs (mirror families)
    rotate: bool = True                  # random 90-degree rotations of chiral parts
    near_miss: str = "twin"              # "twin": mirror twin; "other": any other SKU; "cross": never the twin

    def validate(self):
        if not 4 <= self.items_per_shipment <= G.MAX_ITEMS_PER_AREA:
            raise ValueError("items_per_shipment must be 4..8")
        if self.mirror_pairs not in (1, 2):
            raise ValueError("mirror_pairs must be 1 or 2")
        if self.near_miss not in ("twin", "other", "cross"):
            raise ValueError("near_miss must be 'twin', 'other' or 'cross'")


@dataclass
class Item:
    item_id: str
    sku: str
    owner: str
    area: str
    slot: int
    rotation: int = 0
    dx: int = 0          # pixel offsets; only fault injection uses them
    dy: int = 0
    tag_visible: bool = True


@dataclass
class Scene:
    family: str
    ownership: str
    catalog: list
    orders: dict
    items: list = field(default_factory=list)

    def to_json(self):
        return asdict(self)

    @staticmethod
    def from_json(data):
        scene = Scene(**{k: v for k, v in data.items() if k != "items"})
        scene.items = [Item(**i) for i in data["items"]]
        return scene


# --- oracle ---------------------------------------------------------------------

def inventories(scene: Scene):
    return {s: Counter(i.sku for i in scene.items if i.owner == s) for s in G.SHIPMENTS}


def oracle_answer(scene: Scene):
    inv = inventories(scene)
    return sorted(s for s in G.SHIPMENTS
                  if inv[s] == Counter({k: v for k, v in scene.orders[s].items() if v}))


# --- generation -----------------------------------------------------------------

def _catalog_for(mode, diff: Difficulty, rng):
    if mode == "basic":
        return list(G.BASIC_SKUS)
    pairs = list(G.CHIRAL_PAIRS)
    rng.shuffle(pairs)
    return [sku for pair in pairs[:diff.mirror_pairs] for sku in pair]


def _random_order(catalog, n, rng):
    while True:
        counts = Counter(rng.choice(catalog) for _ in range(n))
        if len(counts) >= 2:
            return {sku: counts.get(sku, 0) for sku in catalog}


def _near_miss(order, catalog, diff, rng):
    inv = dict(order)
    present = [s for s in catalog if inv[s] > 0]
    x = rng.choice(present)
    twin = G.CATALOG[x].get("twin")
    if diff.near_miss == "twin" and twin in catalog:
        y = twin
    elif diff.near_miss == "cross":
        pool = [s for s in catalog if s not in (x, twin)]
        if not pool:
            raise ValueError("near_miss='cross' needs a catalogue with a non-twin SKU (mirror_pairs=2)")
        y = rng.choice(pool)
    else:
        y = rng.choice([s for s in catalog if s != x])
    inv[x] -= 1
    inv[y] += 1
    return inv


def _rotation(sku, diff, rng):
    if G.CATALOG[sku]["kind"] == "poly" and diff.rotate:
        return rng.choice((0, 90, 180, 270))
    return 0


def _place(scene: Scene, rng, diff):
    """Assign areas/slots (and rotations) to every item."""
    if scene.ownership == "box":
        for s in G.SHIPMENTS:
            mine = [i for i in scene.items if i.owner == s]
            slots = rng.sample(range(G.MAX_ITEMS_PER_AREA), len(mine))
            for item, slot in zip(mine, slots):
                item.area, item.slot = s, slot
    else:
        positions = [(a, k) for a in G.SHIPMENTS for k in range(G.MAX_ITEMS_PER_AREA)]
        chosen = rng.sample(positions, len(scene.items))
        for item, (area, slot) in zip(scene.items, chosen):
            item.area, item.slot = area, slot
    for item in scene.items:
        item.rotation = _rotation(item.sku, diff, rng)


def make_original(family, diff: Difficulty, target, rng):
    diff.validate()
    mode, ownership = FAMILIES[family]
    catalog = _catalog_for(mode, diff, rng)
    orders, items = {}, []
    for s in G.SHIPMENTS:
        order = _random_order(catalog, diff.items_per_shipment, rng)
        inv = order if s in target else _near_miss(order, catalog, diff, rng)
        orders[s] = order
        for sku, qty in inv.items():
            for _ in range(qty):
                items.append(Item(item_id="", sku=sku, owner=s, area=s, slot=0))
    rng.shuffle(items)
    for k, item in enumerate(items):
        item.item_id = f"it{k:02d}"
    scene = Scene(family=family, ownership=ownership, catalog=catalog, orders=orders, items=items)
    _place(scene, rng, diff)
    assert oracle_answer(scene) == sorted(target)
    return scene


def make_counterfactual(scene: Scene, rng):
    """Exchange ownership of two different-SKU items so the answer changes."""
    base = oracle_answer(scene)
    a_items = [i for i in scene.items if i.owner == "A"]
    b_items = [i for i in scene.items if i.owner == "B"]
    candidates = []
    for a in a_items:
        for b in b_items:
            if a.sku == b.sku:
                continue
            trial = copy.deepcopy(scene)
            ta = next(i for i in trial.items if i.item_id == a.item_id)
            tb = next(i for i in trial.items if i.item_id == b.item_id)
            ta.owner, tb.owner = "B", "A"
            if trial.ownership == "box":
                (ta.area, ta.slot), (tb.area, tb.slot) = (tb.area, tb.slot), (ta.area, ta.slot)
            if oracle_answer(trial) != base:
                candidates.append(trial)
    if not candidates:
        return None
    return rng.choice(candidates)


def make_invariant(scene: Scene, diff: Difficulty, rng):
    """Re-arrange and re-rotate without changing ownership: same answer."""
    trial = copy.deepcopy(scene)
    for _ in range(20):
        _place(trial, rng, diff)
        if any((i.area, i.slot, i.rotation) != (j.area, j.slot, j.rotation)
               for i, j in zip(trial.items, scene.items)):
            break
    assert oracle_answer(trial) == oracle_answer(scene)
    return trial


def make_group(family, diff: Difficulty, target, rng, max_tries=50):
    for _ in range(max_tries):
        original = make_original(family, diff, target, rng)
        counterfactual = make_counterfactual(original, rng)
        if counterfactual is None:
            continue
        invariant = make_invariant(original, diff, rng)
        g = {"original": original, "counterfactual": counterfactual, "invariant": invariant}
        # Pair invariants: same question/orders, same global inventory, same per-shipment totals.
        for v in g.values():
            assert v.orders == original.orders
            assert Counter(i.sku for i in v.items) == Counter(i.sku for i in original.items)
            assert Counter(i.owner for i in v.items) == Counter(i.owner for i in original.items)
        assert oracle_answer(counterfactual) != oracle_answer(original)
        assert oracle_answer(invariant) == oracle_answer(original)
        return g
    raise RuntimeError("could not build a valid group")


# --- public text ----------------------------------------------------------------

ANSWER_CONTRACT = (
    "Which shipments, A and/or B, exactly match their displayed individual orders? "
    "Every required item must be present and no extra items are allowed. "
    "Return only one JSON object with the key \"answer\" and an array of unique "
    "matching shipment IDs in alphabetical order; use an empty array if neither "
    "matches. Use \"answer\": null only if the supplied evidence is insufficient "
    "to determine which shipments match."
)


def question_for(family):
    mode, ownership = FAMILIES[family]
    parts = []
    if ownership == "tag":
        parts.append("The large letter tag under each item determines its shipment owner. "
                     "The two staging areas are neutral; where an item sits does not "
                     "determine ownership.")
    else:
        parts.append("An item belongs to the shipment box that contains it.")
    if mode == "mirror":
        parts.append("Use the part icons on the order cards as the legend. Rotating a part "
                     "does not change its SKU, but a mirror image is a different SKU. "
                     "Each connected coloured shape is one item.")
    parts.append(ANSWER_CONTRACT)
    return " ".join(parts)


def facts_text(scene: Scene):
    """Text-only control: the scene's facts without the image (and without the answer)."""
    import json
    label = lambda s: G.CATALOG[s]["label"]
    data = {
        "ownership_rule": ("Ownership tag decides the shipment." if scene.ownership == "tag"
                           else "Shipment box containment decides the shipment."),
        "orders": {s: {label(k): v for k, v in scene.orders[s].items()} for s in G.SHIPMENTS},
        "items_by_shipment": {s: [label(i.sku) for i in scene.items if i.owner == s]
                              for s in G.SHIPMENTS},
        "matching_rule": "All required items and no extras.",
    }
    return ("Structured facts for the same task. The item lists contain individual items; "
            "they do not state which orders match.\n" + json.dumps(data, indent=2))
