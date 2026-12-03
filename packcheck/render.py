"""Deterministic Pillow renderer for PackCheck scenes."""
from __future__ import annotations

from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from . import grammar as G


@lru_cache(maxsize=None)
def font(size, bold=False):
    return ImageFont.truetype(str(G.FONT_BOLD if bold else G.FONT_REGULAR), size)


def _text(d, xy, text, size, bold=False, fill=G.INK, anchor="la"):
    d.text(xy, text, font=font(size, bold), fill=fill, anchor=anchor)


def draw_sku(d, center, sku, *, icon=False, rotation=0):
    spec = G.CATALOG[sku]
    x, y = center
    color = spec["color"]
    if spec["kind"] == "basic":
        r = G.BASIC_ICON_R if icon else G.BASIC_ITEM_R
        if spec["shape"] == "circle":
            d.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=G.NAVY, width=G.OUTLINE_W)
        elif spec["shape"] == "square":
            d.rectangle((x - r, y - r, x + r, y + r), fill=color, outline=G.NAVY, width=G.OUTLINE_W)
        else:
            d.polygon([(x, y - r - 4), (x - r - 6, y + r - 2), (x + r + 6, y + r - 2)],
                      fill=color, outline=G.NAVY, width=G.OUTLINE_W)
        return
    cell = G.ICON_CELL if icon else G.ITEM_CELL
    cells = G.rotate_cells(spec["cells"], rotation)
    cols = max(a for a, _ in cells) + 1
    rows = max(b for _, b in cells) + 1
    left = round(x - cols * cell / 2)
    top = round(y - rows * cell / 2)
    for a, b in cells:
        d.rectangle((left + a * cell, top + b * cell, left + (a + 1) * cell - 1, top + (b + 1) * cell - 1),
                    fill=color)
    width = 2 if icon else G.OUTLINE_W
    for a, b in cells:  # outline only exposed edges: one connected shape, not five boxes
        for (na, nb), (x1, y1, x2, y2) in (
            ((a - 1, b), (a, b, a, b + 1)), ((a + 1, b), (a + 1, b, a + 1, b + 1)),
            ((a, b - 1), (a, b, a + 1, b)), ((a, b + 1), (a, b + 1, a + 1, b + 1)),
        ):
            if (na, nb) not in cells:
                d.line((left + x1 * cell, top + y1 * cell, left + x2 * cell, top + y2 * cell),
                       fill=G.NAVY, width=width)


def _order_card(d, s, scene):
    x0, y0, x1, y1 = G.CARD_RECTS[s]
    d.rounded_rectangle((x0, y0, x1, y1), radius=18, fill=G.WHITE, outline=G.LINE, width=2)
    _text(d, (x0 + 24, y0 + 14), f"ORDER FOR SHIPMENT {s}", 24, True)
    for j, sku in enumerate(scene.catalog):
        cx, cy = G.card_icon_center(s, j)
        draw_sku(d, (cx, cy), sku, icon=True)
        _text(d, (cx + G.CARD_QTY_DX, cy), f"×{scene.orders[s][sku]}", G.QTY_FONT_SIZE, True,
              fill=G.NAVY, anchor="lm")
        _text(d, (cx, cy + 44), sku.upper() if len(sku) > 1 else f"SKU {sku}", 14, False,
              fill=G.MUTED, anchor="mm")


def render(scene) -> Image.Image:
    im = Image.new("RGB", (G.WIDTH, G.HEIGHT), G.BG)
    d = ImageDraw.Draw(im)
    mirror = any(G.CATALOG[s]["kind"] == "poly" for s in scene.catalog)
    _text(d, (40, 24), "PACKCHECK  |  DISPATCH ORDER CHECK", 19, True, fill=G.MUTED)
    _text(d, (40, 50), "Which shipments match their orders?", 34, True, fill=G.NAVY)
    rule = ("Ownership follows each item's A/B tag, not where it sits."
            if scene.ownership == "tag" else
            "Ownership follows shipment-box containment.")
    _text(d, (40, 98), rule, 19, True)
    if mirror:
        _text(d, (40, 124), "Rotation keeps a part's SKU; a mirror image is a different SKU.", 19, True)
    for s in G.SHIPMENTS:
        _order_card(d, s, scene)
    _text(d, (40, 356), "Match the quantity of EVERY SKU. Missing or extra items make a shipment incorrect.",
          19, True)
    for s in G.SHIPMENTS:
        x0, y0, x1, y1 = G.AREA_RECTS[s]
        d.rounded_rectangle((x0, y0, x1, y1), radius=18, fill=G.WHITE, outline=G.NAVY, width=4)
        if scene.ownership == "tag":
            title = "STAGING LEFT" if s == "A" else "STAGING RIGHT"
            _text(d, (x0 + 24, y0 + 14), title, 26, True, fill=G.NAVY)
            _text(d, (x0 + 24, y0 + 50), "Neutral area: read each item's owner tag.", 16, fill=G.MUTED)
        else:
            _text(d, (x0 + 24, y0 + 14), f"SHIPMENT {s}", 26, True, fill=G.NAVY)
    for item in scene.items:
        cx, cy = G.slot_center(item.area, item.slot)
        cx, cy = cx + item.dx, cy + item.dy
        draw_sku(d, (cx, cy), item.sku, rotation=item.rotation)
        if scene.ownership == "tag" and item.tag_visible:
            tx, ty = cx, cy + G.TAG_DY
            d.rounded_rectangle((tx - G.TAG_W // 2, ty - G.TAG_H // 2, tx + G.TAG_W // 2, ty + G.TAG_H // 2),
                                radius=7, fill=G.WHITE, outline=G.NAVY, width=3)
            _text(d, (tx, ty), item.owner, G.TAG_FONT_SIZE, True, fill=G.NAVY, anchor="mm")
    _text(d, (40, 950), "Answer with the matching shipment IDs: A, B, both, or neither.", 19)
    return im
