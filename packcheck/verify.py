"""Independent pixel verifier.

Reads ONLY the delivered PNG plus the public grammar (layout, colours, fonts) and
the public ownership rule stated in the question. It never sees the generator's
scene, item positions, owners or answer. It recovers:

  * each order card: legend icons (shape signatures) and quantities (glyph OCR)
  * every item in the two areas: shape signature, and its owner
    (box containment, or the A/B tag read from pixels)

and recomputes the answer from those recovered facts. `certify` then compares the
recovered facts with what the generator claims; any disagreement or anomaly
(unreadable glyph, merged/occluded shape, item straddling a border, missing tag)
rejects the task.

This module deliberately does not import generator.py or render.py.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from . import grammar as G

COLOR_TOL = 14
DARK_LUMA = 140
EIGHT = np.ones((3, 3), dtype=bool)


# --- primitives --------------------------------------------------------------------

def load_rgb(path_or_image):
    im = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    return np.asarray(im.convert("RGB"), dtype=np.int16)


def color_mask(arr, hex_color):
    rgb = np.array(G.hex_rgb(hex_color), dtype=np.int16)
    return np.all(np.abs(arr - rgb) <= COLOR_TOL, axis=-1)


def dark_mask(arr):
    luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    return luma < DARK_LUMA


def blobs(mask, min_area):
    labels, n = ndimage.label(mask, structure=EIGHT)
    out = []
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        sub = labels[sl] == k
        area = int(sub.sum())
        if area >= min_area:
            out.append((sl, sub, area))
    return out


def sig_key(sig):
    kind, color, shape = sig
    if kind == "poly":
        shape = ";".join(f"{x},{y}" for x, y in shape)
    return f"{kind}|{color}|{shape}"


# --- shape recognition -----------------------------------------------------------------

def classify_shape(color, sub, cell, basic_r):
    """Return a signature tuple or None if the blob is not a clean single item."""
    h, w = sub.shape
    spec_kind = next(v["kind"] for v in G.CATALOG.values() if v["color"] == color)
    if spec_kind == "basic":
        expected = 2 * basic_r
        if not (expected - 14 <= w <= expected + 18 and expected - 14 <= h <= expected + 14):
            return None
        fill = sub.sum() / float(h * w)
        if fill > 0.92:
            shape = "square"
        elif 0.68 <= fill <= 0.9:
            shape = "circle"
        elif 0.38 <= fill <= 0.62:
            shape = "triangle"
        else:
            return None
        return ("basic", color, shape)
    # Polyomino: interior is inset by the outline; snap the bbox to the cell grid.
    cols = round((w + 3) / cell)
    rows = round((h + 3) / cell)
    if not (1 <= cols <= 5 and 1 <= rows <= 5):
        return None
    if abs(cols * cell - (w + 3)) > 5 or abs(rows * cell - (h + 3)) > 5:
        return None
    cells = set()
    for i in range(cols):
        for j in range(rows):
            px = int((i + 0.5) * cell) - 2
            py = int((j + 0.5) * cell) - 2
            px, py = min(max(px, 0), w - 1), min(max(py, 0), h - 1)
            patch = sub[max(py - 2, 0):py + 3, max(px - 2, 0):px + 3]
            frac = patch.mean()
            if frac > 0.8:
                cells.add((i, j))
            elif frac > 0.2:
                return None  # a partial cell: occlusion or distortion
    if len(cells) != 5 or int(sub.sum()) < 5 * (cell - 4) ** 2:
        return None
    return ("poly", color, G.canonical_cells(cells))


# --- glyph reading ---------------------------------------------------------------------

@lru_cache(maxsize=None)
def glyph_templates(chars, size):
    font = ImageFont.truetype(str(G.FONT_BOLD), size)
    out = {}
    for ch in chars:
        im = Image.new("L", (size * 2, size * 2), 255)
        ImageDraw.Draw(im).text((size // 2, size // 2), ch, font=font, fill=0)
        m = np.asarray(im) < DARK_LUMA
        ys, xs = np.nonzero(m)
        out[ch] = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return out


def match_glyph(sub, templates):
    best, best_score = None, -1.0
    for ch, t in templates.items():
        th, tw = t.shape
        if not (0.6 < sub.shape[0] / th < 1.6 and 0.4 < sub.shape[1] / tw < 2.5):
            continue
        resized = np.asarray(Image.fromarray(sub.astype(np.uint8) * 255).resize((tw, th), Image.NEAREST)) > 127
        inter = np.logical_and(resized, t).sum()
        union = np.logical_or(resized, t).sum()
        score = inter / union if union else 0.0
        if score > best_score:
            best, best_score = ch, score
    return best, best_score


def read_text_run(arr, box, chars, size, min_score=0.6):
    x0, y0, x1, y1 = box
    region = dark_mask(arr[y0:y1, x0:x1])
    parts = sorted(blobs(region, min_area=6), key=lambda b: b[0][1].start)
    text, scores = "", []
    templates = glyph_templates(chars, size)
    for sl, sub, _ in parts:
        ch, score = match_glyph(sub, templates)
        if ch is None or score < min_score:
            return None, scores
        text += ch
        scores.append(round(float(score), 3))
    return text, scores


# --- scene reading ------------------------------------------------------------------------

def _item_blobs(arr, region):
    x0, y0, x1, y1 = region
    crop = arr[y0:y1, x0:x1]
    found = []
    for color in G.ITEM_COLORS:
        for (ys, xs), sub, area in blobs(color_mask(crop, color), min_area=60):
            sl = (slice(ys.start + y0, ys.stop + y0), slice(xs.start + x0, xs.stop + x0))
            found.append((color, sl, sub, area))
    return found


def read_orders(arr, anomalies):
    orders = {}
    for s in G.SHIPMENTS:
        x0, y0, x1, y1 = G.CARD_RECTS[s]
        card = {}
        for j in range(G.MAX_CATALOG):
            cx, cy = G.card_icon_center(s, j)
            if cx + 100 > x1:
                break
            window = (cx - 34, cy - 34, cx + 34, cy + 34)
            icons = _item_blobs(arr, window)
            if not icons:
                continue
            if len(icons) != 1:
                anomalies.append(f"card {s} slot {j}: {len(icons)} icon blobs")
                continue
            color, sl, sub, _ = icons[0]
            sig = classify_shape(color, sub, G.ICON_CELL, G.BASIC_ICON_R)
            if sig is None:
                anomalies.append(f"card {s} slot {j}: unrecognised icon")
                continue
            qx = cx + G.CARD_QTY_DX - 4
            text, _ = read_text_run(arr, (qx, cy - 26, qx + 96, cy + 26), "×0123456789", G.QTY_FONT_SIZE)
            if not text or text[0] != "×" or not text[1:].isdigit():
                anomalies.append(f"card {s} slot {j}: unreadable quantity {text!r}")
                continue
            key = sig_key(sig)
            if key in card:
                anomalies.append(f"card {s}: duplicate legend icon")
            card[key] = int(text[1:])
        orders[s] = card
    return orders


def read_items(arr, ownership, anomalies):
    items = []
    region = (G.AREA_RECTS["A"][0], G.AREA_RECTS["A"][1], G.AREA_RECTS["B"][2], G.AREA_RECTS["B"][3])
    for color, sl, sub, area in _item_blobs(arr, region):
        ys, xs = sl
        bx0, bx1, by0, by1 = xs.start, xs.stop, ys.start, ys.stop
        cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
        sig = classify_shape(color, sub, G.ITEM_CELL, G.BASIC_ITEM_R)
        if sig is None:
            anomalies.append(f"item at ({cx},{cy}): unrecognised or merged shape")
            continue
        inside = [s for s, (x0, y0, x1, y1) in G.AREA_RECTS.items()
                  if bx0 >= x0 + 8 and bx1 <= x1 - 8 and by0 >= y0 + 8 and by1 <= y1 - 8]
        if len(inside) != 1:
            anomalies.append(f"item at ({cx},{cy}): not cleanly inside one area")
            continue
        if ownership == "box":
            owner = inside[0]
        else:
            tx, ty = cx, cy + G.TAG_DY
            # crop inside the tag frame so its border is excluded
            text, _ = read_text_run(arr, (tx - 21, ty - 15, tx + 21, ty + 15), "AB", G.TAG_FONT_SIZE)
            if text not in ("A", "B"):
                anomalies.append(f"item at ({cx},{cy}): unreadable owner tag {text!r}")
                continue
            owner = text
        items.append({"center": [cx, cy], "signature": sig_key(sig), "owner": owner})
    return items


def read_scene(path_or_image, ownership):
    arr = load_rgb(path_or_image)
    anomalies = []
    orders = read_orders(arr, anomalies)
    items = read_items(arr, ownership, anomalies)
    inventories = {s: dict(Counter(i["signature"] for i in items if i["owner"] == s)) for s in G.SHIPMENTS}
    answer = sorted(s for s in G.SHIPMENTS
                    if inventories[s] == {k: v for k, v in orders[s].items() if v})
    return {"orders": orders, "inventories": inventories, "items": items,
            "answer": answer, "anomalies": anomalies}


# --- certification gate -------------------------------------------------------------------

def claimed_facts(scene_json):
    """Translate the generator's claimed scene into signature space (no pixels)."""
    key = lambda sku: sig_key(G.sku_signature(sku))
    orders = {s: {key(k): v for k, v in scene_json["orders"][s].items()} for s in G.SHIPMENTS}
    inv = {s: dict(Counter(key(i["sku"]) for i in scene_json["items"] if i["owner"] == s))
           for s in G.SHIPMENTS}
    return orders, inv, len(scene_json["items"])


def certify(path_or_image, scene_json, claimed_answer):
    recovered = read_scene(path_or_image, scene_json["ownership"])
    reasons = list(recovered["anomalies"])
    orders, inv, n = claimed_facts(scene_json)
    if recovered["orders"] != orders:
        reasons.append("order cards disagree with claimed orders")
    if recovered["inventories"] != inv:
        reasons.append("recovered shipment contents disagree with claimed contents")
    if len(recovered["items"]) != n:
        reasons.append(f"recovered {len(recovered['items'])} items, claimed {n}")
    if recovered["answer"] != sorted(claimed_answer):
        reasons.append(f"pixel answer {recovered['answer']} != claimed answer {sorted(claimed_answer)}")
    return {"certified": not reasons, "reasons": reasons, "recovered_answer": recovered["answer"],
            "recovered": recovered}
