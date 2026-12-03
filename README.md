# PackCheck — a certified Visual Task Factory

Innodata AI Hackathon 2026, Track 2 (Visual Task Factory).

PackCheck generates warehouse dispatch images. Each image shows two shipment orders and a set of packed parts. The model must answer one question: **which shipments, A and/or B, exactly match their orders?** The hard parts are:

- **Ownership binding.** The same global parts can be split differently between shipments, and the split changes the answer.
- **Chirality.** Mirror-image parts (H/K, D/G) are different SKUs, but a rotated part keeps its SKU.

## What makes it a factory, not a dataset

| Piece | File |
|---|---|
| Public grammar shared by renderer and verifier (layout, colours, catalogue) | `packcheck/grammar.py` |
| Seeded generator, symbolic oracle, 3-variant groups | `packcheck/generator.py` |
| Renderer (PIL, bundled DejaVu fonts) | `packcheck/render.py` |
| Independent pixel verifier (numpy/scipy/PIL; never reads the generator) | `packcheck/verify.py` |
| Certification gate, dataset builder, recertify | `packcheck/dataset.py` |
| Planted-fault mutation suite (8 fault classes) | `packcheck/faults.py` |
| Strict evaluator: image / facts / no_image conditions, pair metrics | `packcheck/evaluate.py` |

The three variants in each group:

- **original**: the scene as generated.
- **counterfactual**: two parts swap shipments. The global inventory is identical, but the answer must change.
- **invariant**: parts are re-placed and re-rotated. The answer must stay the same.

A model scores a pair only if it gets **both** images right.

There are four families: `basic_box`, `basic_tag`, `mirror_box`, `mirror_tag`.
- *box*: a part belongs to the shipment area it sits in.
- *tag*: areas are neutral, and an A/B tag under each part decides ownership.

## Quick start (no API keys, no network)

```bash
docker build -t packcheck .
docker run --rm --network none packcheck     # tests + recertify sample + fault suite
```

Locally (Python 3.13):

```bash
pip install -r requirements.txt
python -m pytest -q tests
python -m packcheck generate  --out data/new --groups 32 --seed 7
python -m packcheck recertify --dataset data/sample
python -m packcheck faults    --per-class 12 --seed 0
```

## Evaluating a model

Keys are read only from environment variables (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`, …).

```bash
python -m packcheck evaluate --dataset data/sample --provider openrouter \
  --model nvidia/nemotron-3.5-super-vl:free --condition image \
  --max-output-tokens 16384 --out runs/nemotron-image.jsonl
python -m packcheck summarize runs/*.jsonl
```

Use `--dry-run` to see the plan without making network calls. Runs can be resumed, and a completed answer is never re-rolled.

## Validation evidence (`evidence/`)

| Check | Result |
|---|---|
| Sample dataset (seed 7): 32 groups × 3 variants | 96/96 images certified, 0 groups rejected |
| Answer balance (originals) | none 8 / A 8 / B 8 / A+B 8 |
| Recertify (hash + pixels), Windows and Linux Docker | 96/96 |
| Planted faults: remove, add, identity flip, ownership flip, quantity, stale answer, overlap, boundary/tag | 96/96 detected |
| Unit tests | 38 passed |

## Model findings (first pass)

On images, gemini-3.5-flash-lite scores **28%**, no better than with no image at all (31%). From text facts it scores 81%. Nemotron-3.5 gets every basic task right (18/18) but only 2/8 on mirror_tag. See [`evidence/EVAL_FINDINGS.md`](evidence/EVAL_FINDINGS.md).

## Docs

- [`docs/TECHNICAL.md`](docs/TECHNICAL.md): design, variation strategy, protocol, assumptions, prior art
- [`docs/VALIDATION.md`](docs/VALIDATION.md): all validation evidence and how to reproduce it

## Prior art (credited, not claimed as new)

- Innodata's own seed-driven visual-logic generator, which includes a "chirality trap".
- NEEDLEPOINT (another Track 2 entry with a pixel verifier and planted faults).
- Counterfactual and invariant pairs come from the robustness-evaluation literature.

What PackCheck adds is the combination: ownership-binding counterfactuals with identical global inventory, chirality as a calibrated hardness lever, and an independent verifier gate on every image.

Fonts: DejaVu (see `packcheck/fonts/LICENSE_DEJAVU`).
