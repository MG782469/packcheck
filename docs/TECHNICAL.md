# PackCheck — Technical Explanation

## 1. The task

PackCheck makes warehouse dispatch images. Each image shows:

- **Two order cards**, one for shipment A and one for shipment B. Each card lists SKUs, each with an icon and a quantity, such as `×3`.
- **Two item areas** holding the packed parts.

The question is always the same: *Which shipments, A and/or B, exactly match their orders?* It has four possible answers: `[]`, `["A"]`, `["B"]`, or `["A","B"]`.

The model must reply with exactly one JSON object, `{"answer": [...]}`. It may return `null` only when the evidence is insufficient.

Solving the task takes three skills together:

1. **Reading the cards.** The model must find each SKU icon and read its quantity glyph.
2. **Identifying each part.** Basic shapes are told apart by shape. For chiral parts, a rotated part keeps its SKU, but its mirror image is a *different* SKU.
3. **Binding ownership.** The model must work out which shipment owns each part, by area (box families) or by the A/B tag printed under the part (tag families).

## 2. Families

| Family | Parts | Who owns an item |
|---|---|---|
| `basic_box` | circle, triangle, square (each its own colour) | the area it sits in |
| `basic_tag` | same | the A/B tag under it; the areas are neutral "staging" zones |
| `mirror_box` | chiral pentomino pairs: H/K (F-shape and its mirror), D/G (L-shape and its mirror) | area |
| `mirror_tag` | same | tag |

Both parts of a mirror pair have the **same colour**, so colour gives no clue about which is which. The SKU names H/K and D/G were chosen on purpose: they do not suggest pentomino letters. In the pilot, "P/Q" names confused a model.

## 3. The factory pipeline

```
seed ─► generator (symbolic scene + oracle) ─► renderer (PNG)
                                                   │
               public grammar (layout, colours, fonts, catalogue)
                                                   │
                     independent pixel verifier ◄──┘
                                │
                   certification gate  ──► kept or the whole group is dropped
```

- **`grammar.py`** is the public contract. It holds the canvas size, card and area rectangles, the slot grid, tag geometry, colours, the bundled DejaVu fonts, and the catalogue of shapes. Both the renderer and the verifier read it. It contains no per-task data.
- **`generator.py`** builds scenes:
  - Each shipment gets a random order (at least 2 distinct SKUs).
  - A shipment that should match gets exactly its order.
  - A shipment that should not match gets a **near miss**: one item is swapped for another SKU, so its total item count stays the same. With `near_miss="twin"` the swap uses the mirror twin, the hardest case.
  - Items are placed in slots and polyominoes get a random rotation (0/90/180/270).
  - `oracle_answer` recomputes the answer from the symbolic scene.
- **`render.py`** draws the scene with PIL. Polyominoes are filled cell by cell, and only their outer edges are outlined. Fonts are bundled, so output is identical on Windows and Linux (shown by matching hashes inside Docker).
- **`verify.py`** is the **independent verifier**. It imports only `grammar`, numpy, scipy.ndimage and PIL, never the generator or the renderer. From pixels alone it recovers:
  - order-card icons, via colour masks, connected components and shape classification;
  - quantities, via template-matching OCR against DejaVu Bold glyphs;
  - every item's shape signature, which for polyominoes is the canonical cell set under rotation, so it is reflection-sensitive;
  - every item's owner, from area containment with an 8 px inset, or by reading the tag glyph.

  It then recomputes the answer and compares everything with what the generator claims.
- **`dataset.py`** renders and certifies every image. If any image in a group fails, the **whole group is dropped** and logged in `build_report.json`, so pairs are never broken and failures are never silently swapped out.
  - **Parallel and still deterministic.** All randomness that links groups (each group's seed, family and target answer) is drawn from the master seed up front. Each group is then a pure function of its job, so `--workers N` renders and certifies groups in a process pool and the output is byte-identical to a sequential build. Measured on a 12-core laptop, 32 groups / 96 images: 31.4 s with 1 worker, 9.5 s with 4, 7.3 s with 8 (4.3×); every configuration matched `data/sample` byte for byte (`scripts/bench_generate.py`, `evidence/bench_generate.json`).
- **`manifest.py`** writes provenance next to every output: `manifest.json` in each dataset and `<run>.manifest.json` beside each run file (one entry per invocation, so resumed runs keep their history). It records the git commit and whether the tree was dirty, Python and library versions, the command, the settings and the `tasks.jsonl` SHA-256. Key-like settings are dropped, so no secret is ever written.
- **`mock.py`** is an offline model provider for testing the evaluation loop with no key and no network. It sees only the wire payload, never the dataset. `mock-pixel` answers by running the independent verifier on the image in the payload (a perfect-perception reference); `mock-constant`, `mock-malformed`, `mock-error`, `mock-429`, `mock-503`, `mock-hang` and a seeded `mock-chaos` mix inject each failure mode the real providers showed us.

## 4. Variation strategy: groups of three

Each group has three variants. All three share the same orders, the same global item multiset, and the same number of items per shipment.

| Variant | Change | Answer |
|---|---|---|
| `original` | — | target |
| `counterfactual` | Two items with **different SKUs** swap owners. In box mode they swap positions; in tag mode only the tags swap. | **must change** |
| `invariant` | All items are re-placed and re-rotated; ownership is unchanged. | **must stay the same** |

The counterfactual is the core idea. Counting every part in the image gives the *same* totals in both images. Only binding the right items to the right shipment separates them. A model that answers from global counts or answer priors gives the same answer to both images and fails the pair.

Generation knobs (`Difficulty`):

- `items_per_shipment`: 4, 6 or 8
- `mirror_pairs`: 1 or 2 chiral pairs in the catalogue
- `rotate`
- `near_miss`: `twin` or `other`

`dataset.py` samples these per group. The target answers rotate so that originals are balanced across all four answers and all four families.

## 5. Evaluation protocol

- **Conditions** (`evaluate.py`):
  - `image`: question plus PNG.
  - `facts`: question plus a text listing of the scene, with no image. This removes perception.
  - `no_image`: question only. This measures guessing and answer priors.
- **Strict scoring.** The reply must be a single JSON object with exactly the key `answer`, containing a unique list of `"A"`/`"B"` or `null`. Markdown fences, extra keys, duplicate keys or prose count as `format_error`.
- **Leak guard.** Before any request is sent, the payload is checked to contain no `expected_answer`, `scene`, `owner`, `group_seed` or `certification` field.
- **Resumable, no re-rolls.** Every request has a content-hash key covering provider, model, condition, task, image hash, prompt hash and settings. A completed answer is never asked again. Only service failures (HTTP 429/5xx) are retried, with backoff of 15/45/90 s.
- **Metrics:**
  - accuracy, broken down by family and by variant;
  - **counterfactual both-correct** and **counterfactual same-answer** rates;
  - invariant both-correct rate;
  - a **95% Wilson confidence interval** on every accuracy, overall and per family.
- **Count-first prompt style** (`--prompt-style count_first`). The model must return its per-shipment SKU counts (`"inventory"`) as well as the answer. We score those counts against the true inventory, which sorts every wrong answer into one of two kinds:
  - **perception error**: the counts are wrong;
  - **reasoning error**: the counts are right, but the answer does not follow from them.
- **Controlled sweeps.** `generate --near-miss {twin,cross} --mirror-pairs 2 --items N` holds every other knob fixed. `cross` guarantees the substituted part is *not* the mirror twin. The shipped sweeps are:
  - `data/sweep_nearmiss_{twin,cross}`: twin vs different-shape swap;
  - `data/sweep_items_{4,8}`: scene density.

  Each sweep has 8 groups (24 certified images) in `mirror_box`, with balanced answers.
- **Human baseline.**
  - `human-sheet` builds one self-contained HTML file: 24 images, one per group, balanced over families, with no answers inside. A rater answers offline and downloads a JSON file.
  - `human-score` grades those files and checks image hashes.
  - Collected: 7 raters (six outside raters, plus Sanskriti from our team, listed separately), answers in `human/answers/`, scores in `evidence/human_baseline.json`. Sheets answered faster than a plausible reading time (median 0.5–1 s per image) are excluded and kept in `human/answers/excluded/`.
- **Gallery.** `gallery` builds an HTML viewer showing every task with its true answer next to each model's answer, filterable to failures (`evidence/gallery.html`).

## 6. Reused components

| Component | Used for | Notes |
|---|---|---|
| Pillow 11.2.1 | rendering; glyph templates for the verifier's OCR | |
| numpy 2.3 / scipy 1.17 (`ndimage.label`) | colour masks and connected components in the verifier | no OpenCV and no ML model inside the verifier |
| DejaVu Sans / Sans Bold | all text in the images | bundled (free licence, `packcheck/fonts/LICENSE_DEJAVU`), so rendering is byte-identical on every platform |
| Python stdlib `urllib` | model API calls | no vendor SDKs; adapters ported from our own pilot runner |
| pytest 9.1 | test suite | |
| Hypothesis 6.170 | property-based tests of the generator, oracle, verifier and parser | derandomized for reproducible runs |
| `python:3.13-slim` | Docker base image | |

Everything else was written for this project: the grammar, generator, renderer, verifier, fault suite, evaluator and metrics.

**Development tools (declared).** The code was written with help from Claude Code, an AI coding assistant. No language model is used anywhere in the pipeline to create, label or check tasks: answers come from the symbolic generator and are certified by the classical pixel verifier. The only models in the system are the ones being evaluated.

## 7. Model choices

We evaluate vision-language models reachable through public APIs, under three conditions (image / facts / no_image):

- **gemini-3.5-flash-lite** (Google AI Studio free tier). A fast, small multimodal model, and a realistic "cheap production" baseline.
- **nvidia/nemotron-3.5-super-vl** (free, via OpenRouter). A reasoning VLM. We give it a 16,384-token output budget, because in the pilot it ran out of budget on mirror tasks at 512 and 4,096 tokens.
- **Adapters are ready** for OpenAI, Anthropic, Gemini, OpenRouter and Mistral. Stronger models can be added with one command and no code changes.

We chose free-tier models on purpose: anyone can reproduce our results without paid access. This also gives a lower bound. A task family that free models already pass would be useless as a benchmark, and ours is not.

The answer is never sent to the model. A payload guard blocks any hidden field before a request leaves the machine.

## 7b. Robustness axis: degraded images

`degrade --level light` makes a copy of a certified dataset that looks like a cheap scan: resolution loss (0.85×), Gaussian blur (r = 0.7), sensor noise (σ = 5) and JPEG compression (quality 60).

- **Why the labels survive.** Every transform is applied to the whole image. No part moves, disappears or changes shape relative to any other part, so the answer cannot change.
- **We still check every image.** Each degraded image is restored using only the *public* grammar: a median filter, a snap to the palette colours, then a 5×5 majority vote. The *unchanged* pixel verifier then runs on the restored image. Any image it cannot recover is rejected, together with its whole group.
- **Result.** `data/sample_light` keeps 81 of 96 images (27 of 32 groups). Four of the five dropped groups are mirror_box: their small order-card icons did not survive. Clean-vs-degraded comparisons must therefore use the **same 27 groups**.
- **Why there is no heavier level.** Stronger settings (scale 0.6, blur 1.1, noise 10, JPEG 32) are still easy for people to read. But our verifier can no longer recover the icons, so those images cannot be certified, and we deliberately do not ship them.
- Degraded images are delivered as JPEG, and the providers send the matching MIME type.

## 8. Assumptions and limits

- The scenes are synthetic and drawn flat in 2D. There is no photo realism, occlusion or perspective. This is deliberate, because it lets every image be machine-certified. The `light` degradation (§7b) adds scan-like blur, noise and JPEG while staying certified. Real photographs remain future work, and certifying them is the hard part.
- The verifier relies on the published grammar: fixed layout, palette and fonts. A different visual style needs its own grammar and its own verifier thresholds.
- Two shipments and a catalogue of at most 4 SKUs per scene. Larger scenes are a knob we have not explored yet.
- So far we have only evaluated free-tier models, one run each at the provider's default temperature.

## 9. Prior art (credited)

- **Innodata's visual-logic generator** (blog, 17 Sep 2026) is seed-driven and includes a "chirality trap". PackCheck uses chirality as one lever among others; we do not claim to have invented it.
- **NEEDLEPOINT** (another Track 2 entry) uses gauges and wiring with a pixel verifier, planted faults and Harbor packages. Verifier gates and mutation testing are established practice.
- **Counterfactual and invariant ("contrast set") evaluation** comes from the robustness literature.

**What PackCheck contributes** is the combination of:

- ownership-binding counterfactuals with an identical global inventory;
- same-colour chiral near-misses as a calibrated hardness lever;
- whole-group certification;
- a strict pair metric that separates perception failure (image vs facts) from guessing (no_image).
