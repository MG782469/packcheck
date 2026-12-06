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
docker run --rm --network none packcheck     # tests + recertify sample + fault suite + offline mock evaluation
```

Locally (Python 3.13):

```bash
pip install -r requirements.txt
python -m pytest -q tests
python -m packcheck generate  --out data/new --groups 32 --seed 7 --workers 8   # parallel, byte-identical output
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

Use `--dry-run` to see the plan without making network calls. Use `--provider mock --model mock-pixel` (or `mock-chaos`, `mock-429`, `mock-hang`, …) to run the whole pipeline offline with no key; see `packcheck/mock.py`. Every run writes `<out>.manifest.json` (git commit, library versions, dataset hash, settings; never keys), and every dataset gets a `manifest.json`. Runs can be resumed, and a completed answer is never re-rolled.

## Validation evidence (`evidence/`)

| Check | Result |
|---|---|
| Sample dataset (seed 7): 32 groups × 3 variants | 96/96 images certified, 0 groups rejected |
| Answer balance (originals) | none 8 / A 8 / B 8 / A+B 8 |
| Recertify (hash + pixels), Windows and Linux Docker | 96/96 |
| Planted faults: remove, add, identity flip, ownership flip, quantity, stale answer, overlap, boundary/tag | 96/96 detected |
| Tests: unit, Hypothesis property tests, offline mock end-to-end + fault injection | 68 passed |
| Offline evaluation with the mock provider (pixel-verifier answers), sample set | 96/96 correct, no network |
| Parallel generation, 32 groups (seed 7), 12-core laptop | 31.4 s → 7.3 s with 8 workers (4.3×), byte-identical to `data/sample` |
| Human check of labels: 7 raters, 24-task sheet (`evidence/human_baseline.json`) | most careful rater 24/24; every task solved by at least one person |

## Model findings (first pass)

When asked to report its counts first, flash-lite gets **all 54 of its wrong answers from miscounting, and none from bad logic**; Nemotron on mirror tasks shows the same split (19 of 19 wrong answers are miscounts). A stronger thinking model (gemini-3.5-flash, all 96 tasks) is perfect on basic tasks (48/48) but only 22/48 on mirror tasks, and spends 14× more reasoning on them. On images, gemini-3.5-flash-lite scores **28%**, no better than with no image at all (31%). From text facts it scores 81%. Nemotron-3.5 (a reasoning VLM) gets basic tasks right 47/48 times, but only 18/48 once mirror-image parts appear. On those it thinks 8× longer and still fails. In a controlled sweep where only the decoy part changes, Nemotron scores **33% with a mirror-twin decoy vs 79% with a different-shape decoy** (same 24 task slots, non-overlapping 95% CIs), so the decoy knob is causal. Item count alone barely matters in a controlled sweep (71% / 79% / 71% at 4 / 6 / 8 items), and scan-like blur/noise/JPEG does not hurt basic tasks (48/48). **Human baseline:** seven people (six outside raters plus Sanskriti from our team) answered the same 24-task sheet. Pooled they score 68%: 81% on basic and 55% on mirror tasks, so mirror parts are hard for people too. But the most careful rater got **24/24**, confirming every label, while gemini-3.5-flash and Nemotron get 16/24 on those tasks (4/12 and 5/12 on mirror). See [`evidence/EVAL_FINDINGS.md`](evidence/EVAL_FINDINGS.md).

## Extras

| Command | What it gives |
|---|---|
| `generate --near-miss {twin,cross} --mirror-pairs 2 --items N` | controlled sweeps (`data/sweep_*`) |
| `degrade --level light` | scan-like blur, noise and JPEG copy, re-certified (`data/sample_light`) |
| `evaluate --prompt-style count_first` | the model also reports SKU counts, which splits perception errors from reasoning errors |
| `human-sheet` / `human-score` | offline HTML answer sheet for human raters, and its grader |
| `gallery` | HTML viewer of every task: true answer vs each model (`evidence/gallery.html`) |

## Docs

- [`docs/TECHNICAL.md`](docs/TECHNICAL.md): design, variation strategy, protocol, assumptions, prior art
- [`docs/VALIDATION.md`](docs/VALIDATION.md): all validation evidence and how to reproduce it

## Prior art (credited, not claimed as new)

- Innodata's own seed-driven visual-logic generator, which includes a "chirality trap".
- NEEDLEPOINT (another Track 2 entry with a pixel verifier and planted faults).
- Counterfactual and invariant pairs come from the robustness-evaluation literature.

What PackCheck adds is the combination: ownership-binding counterfactuals with identical global inventory, chirality as a calibrated hardness lever, and an independent verifier gate on every image.

Fonts: DejaVu (see `packcheck/fonts/LICENSE_DEJAVU`).
