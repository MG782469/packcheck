# PackCheck

**A certified Visual Task Factory: it generates warehouse images where every answer is proven, then shows exactly where AI vision breaks.**

Innodata AI Hackathon 2026 · Challenge 02: Visual Task Factory · **Team Innoverse**: Manas Girdhar (lead), Sanskriti

---

## The task in one picture

Each image shows two shipment orders and a set of packed parts. The model must answer one question:

> **Which shipments, A and/or B, exactly match their orders?** (A, B, both, or neither)

![Original vs counterfactual: same parts, same totals, different answer](docs/assets/counterfactual_pair.png)

*Both images contain the same parts in the same totals. Two parts swap owners, and the correct answer flips from "neither" to "both". A model that only counts everything cannot tell them apart.*

Three visual skills are tested:

![Shipment boundaries, ownership tags, mirror-image parts](docs/assets/three_challenges.png)

| Family | What decides the answer |
|---|---|
| `basic_box` | which shipment area a part sits in |
| `basic_tag` | the A/B tag under each part, not its position |
| `mirror_box`, `mirror_tag` | the same, plus mirror-image parts (H/K, D/G) are **different** SKUs, while a rotated part keeps its SKU |

## Key results

| | Result |
|---|---|
| **Every label is proven** | 96/96 images certified by an independent pixel verifier; 96/96 planted faults caught |
| **Seeing, not thinking, is the bottleneck** | gemini-3.5-flash-lite: 81% from text facts, 28% from the image, 31% with no image at all |
| **Errors are perception errors** | asked to count first, every wrong answer comes from miscounting: flash-lite 54/54, Nemotron on mirror tasks 19/19. Zero logic errors |
| **Mirror parts are a difficulty dial** | Nemotron 47/48 on basic vs 18/48 on mirror; gemini-3.5-flash 48/48 vs 22/48, with 8–14× more reasoning tokens |
| **The dial is causal** | controlled sweep, only the decoy changes: **79% → 33%** (different shape vs mirror twin, 24 tasks each, 95% CIs do not overlap) |
| **Density is not a dial** | controlled sweep at 4 / 6 / 8 items: 71% / 79% / 71%. We report this negative result |
| **People vs models** | 7 people on the same 24 tasks: the most careful scored **24/24**; both models scored 16/24 |

Full write-up: [`evidence/EVAL_FINDINGS.md`](evidence/EVAL_FINDINGS.md). Charts: [`evidence/charts/`](evidence/charts/).

<p align="center">
  <img src="evidence/charts/perception_gap.png" width="32%" alt="Perception gap chart">
  <img src="evidence/charts/mirror_knob.png" width="32%" alt="Mirror knob chart">
  <img src="evidence/charts/nearmiss_knob.png" width="32%" alt="Near-miss sweep chart">
</p>

## Try it in 2 minutes (no API keys, no network)

```bash
docker build -t packcheck .
docker run --rm --network none packcheck
```

This runs the tests, recertifies the sample dataset, runs the fault suite and does a full offline evaluation with a mock model. Expected: 68 tests pass, 96/96 recertified, 96/96 faults detected, mock evaluation 96/96.

Without Docker (Python 3.13):

```bash
pip install -r requirements.txt
python -m pytest -q tests
python -m packcheck generate  --out data/new --groups 32 --seed 7 --workers 8
python -m packcheck recertify --dataset data/sample
python -m packcheck faults    --per-class 12 --seed 0
```

After cloning, open [`evidence/gallery.html`](evidence/gallery.html) in a browser to browse every task with its true answer and each model's answer.

## How it works

```mermaid
flowchart LR
    A[Seed + knobs] --> B[Generator<br/>scene + oracle answer]
    B --> C[Renderer<br/>PNG]
    C --> D[Pixel verifier<br/>answer from pixels only]
    D --> E{Certification gate}
    E -- all 3 images agree --> F[Certified dataset]
    E -- any mismatch --> X[Group dropped]
    F --> G[Evaluator<br/>image / facts / no image]
    G --> H[Findings<br/>metrics, CIs, charts]
```

- **Generator** builds each scene symbolically and computes the answer with an oracle.
- **Pixel verifier** reads the rendered PNG with classic image processing (numpy, scipy, PIL) and recovers the answer **without ever reading the generator**. If the two disagree on any image in a group, the whole group is dropped.
- **Groups of three:** the *original*; a *counterfactual* where two parts swap shipments (same totals, the answer must change); an *invariant* where parts are moved and rotated (the answer must stay the same). A model scores a pair only if it gets **both** images right.
- **Knobs:** family, items per shipment, number of mirror pairs, and the near-miss decoy (mirror twin or different shape). Same seed, same bytes.
- **Fault suite** plants 8 kinds of errors (missing, extra, flipped identity, flipped owner, wrong quantity, stale answer, overlap, boundary/tag) to prove the verifier catches them.

| Component | File |
|---|---|
| Shared grammar (layout, colours, catalogue) | [`packcheck/grammar.py`](packcheck/grammar.py) |
| Generator, oracle, 3-variant groups | [`packcheck/generator.py`](packcheck/generator.py) |
| Renderer | [`packcheck/render.py`](packcheck/render.py) |
| Independent pixel verifier | [`packcheck/verify.py`](packcheck/verify.py) |
| Certification gate, dataset builder | [`packcheck/dataset.py`](packcheck/dataset.py) |
| Planted-fault suite | [`packcheck/faults.py`](packcheck/faults.py) |
| Evaluator and metrics | [`packcheck/evaluate.py`](packcheck/evaluate.py) |

## Evaluate a model

Keys are read only from environment variables (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`) and never written to run files or manifests.

```bash
python -m packcheck evaluate --dataset data/sample --provider openrouter \
  --model nvidia/nemotron-3.5-super-vl:free --condition image \
  --max-output-tokens 16384 --out runs/nemotron-image.jsonl
python -m packcheck summarize runs/*.jsonl
```

- `--dry-run` shows the plan without any network calls.
- `--provider mock --model mock-pixel` runs the whole pipeline offline; `mock-chaos`, `mock-429` and `mock-hang` test failure handling.
- `--condition facts` and `--condition no_image` give the text-only and blind baselines.
- `--prompt-style count_first` makes the model report its counts, which separates perception errors from reasoning errors.
- Runs are resumable, a completed answer is never re-rolled, and every run writes a manifest (git commit, library versions, dataset hash, settings).

More commands:

| Command | What it gives |
|---|---|
| `generate --near-miss {twin,cross} --mirror-pairs 2 --items N` | controlled sweeps (`data/sweep_*`) |
| `degrade --level light` | scan-like blur, noise and JPEG copy, re-certified |
| `human-sheet` / `human-score` | offline answer sheet for people, and its grader |
| `gallery` | HTML viewer of every task vs each model |

## Validation evidence

| Check | Result |
|---|---|
| Sample dataset (seed 7), 32 groups × 3 variants | 96/96 certified, 0 groups rejected |
| Answer balance (originals) | neither 8 / A 8 / B 8 / both 8 |
| Recertify (hash + pixels), Windows and Linux Docker | 96/96 |
| Planted faults, 8 classes | 96/96 detected |
| Tests: unit, Hypothesis property tests, offline end-to-end with fault injection | 68 passed |
| Offline mock evaluation | 96/96 correct, no network |
| Parallel generation, 8 workers | 31.4 s → 7.3 s (4.3×), byte-identical output |
| Human check, 7 people on a 24-task sheet | most careful rater 24/24; every task solved by at least one person |

All raw model responses are in [`runs/`](runs/), human answer sheets in [`human/answers/`](human/answers/).

## Limitations

- Synthetic, flat 2D scenes: no photos, occlusion or perspective. This is deliberate, so every label can be certified.
- Free-tier models only, one run each, default temperature.
- Small human baseline: 7 people on one 24-task sheet. Three rushed sheets were excluded and are kept in `human/answers/excluded/`.
- 2 of 48 Nemotron count-first tasks hit repeated rate limits and are left out.

## Documentation

- [`docs/TECHNICAL.md`](docs/TECHNICAL.md): design, variation strategy, evaluation protocol, assumptions
- [`docs/VALIDATION.md`](docs/VALIDATION.md): all validation evidence and how to reproduce it
- [`evidence/EVAL_FINDINGS.md`](evidence/EVAL_FINDINGS.md): model results, sweeps, human baseline

## Prior art

Credited, not claimed as new:

- Innodata's own seed-driven visual-logic generator, which includes a "chirality trap".
- NEEDLEPOINT, another Track 2 entry with a pixel verifier and planted faults.
- Counterfactual and invariant pairs come from the robustness-evaluation literature.

What PackCheck adds is the combination: ownership-binding counterfactuals with identical global inventory, chirality as a calibrated difficulty dial with a causal test, and an independent verifier gate on every image.

---

Fonts: DejaVu (see `packcheck/fonts/LICENSE_DEJAVU`).
