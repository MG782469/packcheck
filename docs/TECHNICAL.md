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
  - invariant both-correct rate.

## 6. Assumptions and limits

- The scenes are synthetic and drawn flat in 2D. There is no photo realism, occlusion or perspective. This is deliberate, because it lets every image be machine-certified. Making scenes more realistic is future work, and harder to certify.
- The verifier relies on the published grammar: fixed layout, palette and fonts. A different visual style needs its own grammar and its own verifier thresholds.
- Two shipments and a catalogue of at most 4 SKUs per scene. Larger scenes are a knob we have not explored yet.
- So far we have only evaluated free-tier models, one run each at the provider's default temperature.

## 7. Prior art (credited)

- **Innodata's visual-logic generator** (blog, 17 Sep 2026) is seed-driven and includes a "chirality trap". PackCheck uses chirality as one lever among others; we do not claim to have invented it.
- **NEEDLEPOINT** (another Track 2 entry) uses gauges and wiring with a pixel verifier, planted faults and Harbor packages. Verifier gates and mutation testing are established practice.
- **Counterfactual and invariant ("contrast set") evaluation** comes from the robustness literature.

**What PackCheck contributes** is the combination of:

- ownership-binding counterfactuals with an identical global inventory;
- same-colour chiral near-misses as a calibrated hardness lever;
- whole-group certification;
- a strict pair metric that separates perception failure (image vs facts) from guessing (no_image).
