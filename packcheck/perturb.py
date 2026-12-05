"""Label-preserving photometric degradations of certified images (a realism / robustness axis).

Only GLOBAL transforms are applied (resolution loss, blur, sensor noise, JPEG), so no
item moves, disappears or changes shape relative to another - the answer cannot change.
We do not rely on that argument alone: every degraded image is re-certified by
restoring it with the PUBLIC palette (median filter + snap to the grammar colours) and
running the unchanged pixel verifier. Images that cannot be recovered are rejected.
"""
from __future__ import annotations

import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

from . import grammar as G
from .dataset import load_tasks
from .verify import certify

LEVELS = {
    #          resolution  blur radius  noise sigma  JPEG quality
    "light": {"scale": 0.85, "blur": 0.7, "noise": 5.0, "jpeg": 60},
}
# Stronger settings (e.g. scale 0.6 / blur 1.1 / noise 10 / JPEG 32) stay readable to people,
# but our verifier can no longer recover the small order-card icons, so they cannot be
# certified and are deliberately NOT offered: every shipped image must pass the gate.


def degrade(im: Image.Image, level: str, seed: int) -> bytes:
    """Returns the final JPEG bytes (the compression step IS the delivered file)."""
    p = LEVELS[level]
    rng = np.random.default_rng(seed)
    w, h = im.size
    out = im.convert("RGB")
    small = out.resize((round(w * p["scale"]), round(h * p["scale"])), Image.BILINEAR)
    out = small.resize((w, h), Image.BILINEAR)                       # resolution loss
    out = out.filter(ImageFilter.GaussianBlur(p["blur"]))            # optical blur
    arr = np.asarray(out, dtype=np.float32)
    arr += rng.normal(0, p["noise"], arr.shape)                      # sensor noise
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=p["jpeg"])                  # compression
    return buf.getvalue()


def _palette():
    cols = [G.BG, G.WHITE, G.NAVY, G.INK, G.MUTED, G.LINE] + [c for c in G.ITEM_COLORS]
    return np.array([G.hex_rgb(c) for c in dict.fromkeys(cols)], dtype=np.float32)


def restore(im: Image.Image) -> Image.Image:
    """Median-filter, snap each pixel to the nearest public grammar colour, then a 5x5 majority vote."""
    arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    arr = ndimage.median_filter(arr, size=(3, 3, 1))
    pal = _palette()
    idx = ((arr[..., None, :] - pal[None, None, :, :]) ** 2).sum(-1).argmin(-1)
    votes = np.stack([ndimage.uniform_filter((idx == k).astype(np.float32), size=5) for k in range(len(pal))], -1)
    return Image.fromarray(pal[votes.argmax(-1)].astype(np.uint8))


def build(source_dir, out_dir, level, seed=0):
    src, out = Path(source_dir), Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose a new output folder")
    (out / "images").mkdir(parents=True, exist_ok=True)
    kept, rejected = [], []
    for k, t in enumerate(load_tasks(src)):
        jpg = degrade(Image.open(src / t["image"]), level, seed * 100003 + k)
        rel = t["image"].replace(".png", f"-{level}.jpg")
        (out / rel).write_bytes(jpg)
        verdict = certify(restore(Image.open(out / rel)), t["scene"], t["expected_answer"])
        png = jpg
        nt = dict(t)
        nt.update({"image": rel, "image_sha256": hashlib.sha256(png).hexdigest(),
                   "source_image_sha256": t["image_sha256"],
                   "perturbation": {"level": level, **LEVELS[level], "seed": seed * 100003 + k},
                   "certification": {"certified": verdict["certified"], "reasons": verdict["reasons"],
                                     "recovered_answer": verdict["recovered_answer"],
                                     "method": "palette-restore + pixel verifier"}})
        (kept if verdict["certified"] else rejected).append(nt)
    # keep groups complete: drop any group with a rejected variant
    bad = {t["group_id"] for t in rejected}
    final = [t for t in kept if t["group_id"] not in bad]
    for t in kept + rejected:
        if t["group_id"] in bad:
            (out / t["image"]).unlink(missing_ok=True)
    with (out / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for t in final:
            f.write(json.dumps(t) + "\n")
    report = {"source": src.name, "level": level, **LEVELS[level], "seed": seed,
              "images_in": len(kept) + len(rejected), "images_certified": len(final),
              "groups_dropped": sorted(bad),
              "rejections": [{"task_id": t["task_id"], "reasons": t["certification"]["reasons"][:3]} for t in rejected]}
    (out / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def recertify(dataset_dir):
    root = Path(dataset_dir)
    res = []
    for t in load_tasks(root):
        png = (root / t["image"]).read_bytes()
        v = certify(restore(Image.open(root / t["image"])), t["scene"], t["expected_answer"])
        res.append({"task_id": t["task_id"], "hash_ok": hashlib.sha256(png).hexdigest() == t["image_sha256"],
                    "certified": v["certified"], "reasons": v["reasons"]})
    return {"tasks": len(res), "hash_ok": sum(r["hash_ok"] for r in res),
            "certified": sum(r["certified"] for r in res), "failures": [r for r in res if not (r["hash_ok"] and r["certified"])]}
