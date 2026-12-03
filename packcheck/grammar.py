"""PackCheck public visual grammar.

Everything in this module is *public*: canvas layout, colours, fonts and the SKU
catalogue. Both the renderer and the independent pixel verifier may use it.
Nothing per-task (item positions, owners, answers) lives here, so a verifier that
imports this module still has to recover every task fact from the pixels.
"""
from __future__ import annotations

from pathlib import Path

GRAMMAR_VERSION = "packcheck-grammar-1"

WIDTH, HEIGHT = 1400, 1000
SHIPMENTS = ("A", "B")

# Colours (RGB hex). Item fill colours are disjoint from text/frame colours so a
# verifier can segment items by colour.
BG = "#F5F8FA"
WHITE = "#FFFFFF"
NAVY = "#17354B"
INK = "#263B48"
MUTED = "#546D7C"
LINE = "#B9CBD5"

FONT_DIR = Path(__file__).resolve().parent / "fonts"
FONT_REGULAR = FONT_DIR / "DejaVuSans.ttf"
FONT_BOLD = FONT_DIR / "DejaVuSans-Bold.ttf"

# Order cards (one per shipment) and the two item areas below them.
CARD_RECTS = {"A": (40, 152, 680, 337), "B": (720, 152, 1360, 337)}
AREA_RECTS = {"A": (40, 402, 680, 922), "B": (720, 402, 1360, 922)}
CARD_SLOT_X0 = 64          # first icon centre, relative to card left edge
CARD_SLOT_DX = 150         # spacing between icon slots on a card
CARD_ICON_CY = 258         # absolute y of icon centres
CARD_QTY_DX = 34           # quantity text starts this far right of the icon centre
QTY_FONT_SIZE = 30
MAX_CATALOG = 4

# Item slots inside an area: 4 columns x 2 rows.
SLOT_COLS, SLOT_ROWS = 4, 2
SLOT_COL_W = 150
SLOT_X0 = 95               # first column centre, relative to area left edge
SLOT_ROW_Y = (542, 732)    # absolute row centres
MAX_ITEMS_PER_AREA = SLOT_COLS * SLOT_ROWS

# Ownership tags (tag mode): centred under the item.
TAG_DY = 80
TAG_W, TAG_H = 56, 40
TAG_FONT_SIZE = 28

# Item geometry.
ITEM_CELL = 24             # polyomino cell size for items
ICON_CELL = 12             # polyomino cell size for order-card legend icons
BASIC_ITEM_R = 36
BASIC_ICON_R = 20
OUTLINE_W = 3

# --- SKU catalogue -----------------------------------------------------------
# Basic SKUs differ by shape *and* colour. Chiral SKUs come in mirror pairs that
# share a colour, so only handedness distinguishes them. Names are neutral
# letters that are NOT standard pentomino names (F I L N P T U V W X Y Z), to
# avoid name/shape confusion in model reasoning.

def _norm(cells):
    mx = min(x for x, _ in cells)
    my = min(y for _, y in cells)
    return frozenset((x - mx, y - my) for x, y in cells)


def mirror_cells(cells):
    return _norm({(-x, y) for x, y in cells})


def rotate_cells(cells, degrees):
    out = _norm(cells)
    for _ in range((degrees % 360) // 90):
        out = _norm({(-y, x) for x, y in out})  # 90 degrees clockwise in image coords
    return out


def canonical_cells(cells):
    """Rotation-invariant, reflection-sensitive canonical form."""
    forms = [tuple(sorted(rotate_cells(cells, r))) for r in (0, 90, 180, 270)]
    return min(forms)


_F = _norm({(1, 0), (2, 0), (0, 1), (1, 1), (1, 2)})
_L = _norm({(0, 0), (0, 1), (0, 2), (0, 3), (1, 3)})

CATALOG = {
    "circle":   {"kind": "basic", "shape": "circle",   "color": "#187FB8", "label": "Blue circle"},
    "triangle": {"kind": "basic", "shape": "triangle", "color": "#E58225", "label": "Orange triangle"},
    "square":   {"kind": "basic", "shape": "square",   "color": "#24855A", "label": "Green square"},
    "H": {"kind": "poly", "cells": _F, "color": "#7650AA", "twin": "K", "label": "Part H"},
    "K": {"kind": "poly", "cells": mirror_cells(_F), "color": "#7650AA", "twin": "H", "label": "Part K"},
    "D": {"kind": "poly", "cells": _L, "color": "#B8336A", "twin": "G", "label": "Part D"},
    "G": {"kind": "poly", "cells": mirror_cells(_L), "color": "#B8336A", "twin": "D", "label": "Part G"},
}
BASIC_SKUS = ("circle", "triangle", "square")
CHIRAL_PAIRS = (("H", "K"), ("D", "G"))

ITEM_COLORS = sorted({v["color"] for v in CATALOG.values()})


def hex_rgb(value: str):
    value = value.lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def sku_signature(sku: str):
    """Visual identity of a SKU as the verifier would see it (no names)."""
    spec = CATALOG[sku]
    if spec["kind"] == "basic":
        return ("basic", spec["color"], spec["shape"])
    return ("poly", spec["color"], canonical_cells(spec["cells"]))


def slot_center(area: str, slot: int):
    x0 = AREA_RECTS[area][0]
    col, row = slot % SLOT_COLS, slot // SLOT_COLS
    return x0 + SLOT_X0 + col * SLOT_COL_W, SLOT_ROW_Y[row]


def card_icon_center(shipment: str, index: int):
    return CARD_RECTS[shipment][0] + CARD_SLOT_X0 + index * CARD_SLOT_DX, CARD_ICON_CY


# Self-checks on the catalogue: twins are genuine mirror images that no rotation
# can reproduce, and every SKU has a distinct visual signature.
for _a, _b in CHIRAL_PAIRS:
    assert canonical_cells(CATALOG[_a]["cells"]) != canonical_cells(CATALOG[_b]["cells"])
    assert canonical_cells(mirror_cells(CATALOG[_a]["cells"])) == canonical_cells(CATALOG[_b]["cells"])
assert len({sku_signature(s) for s in CATALOG}) == len(CATALOG)
