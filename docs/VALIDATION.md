# PackCheck — Validation Evidence

Every number here comes from files in `evidence/` and can be reproduced with the commands shown. The default Docker run, `docker run --rm --network none packcheck`, repeats checks 1, 3 and 4 offline, then runs the full evaluation pipeline against the offline mock provider.

## 1. Clean certification

```
python -m packcheck generate --out data/sample --groups 32 --seed 7
```

| | Result |
|---|---|
| Groups requested / certified / rejected | 32 / 32 / 0 |
| Images certified by the independent pixel verifier | **96 / 96** |
| Originals by answer | none 8 · A 8 · B 8 · A+B 8 |
| Images per family | 24 each (basic_box, basic_tag, mirror_box, mirror_tag) |

Evidence: `evidence/build_report.json`.

### Controlled sweep datasets

These hold every other knob fixed and vary just one: the kind of mismatch, or the number of items.

| Dataset | Fixed settings | Certified | Mismatch kind in originals |
|---|---|---|---|
| `data/sweep_nearmiss_twin` | mirror_box, 6 items, 2 chiral pairs | 24/24 | twin × 8 |
| `data/sweep_nearmiss_cross` | same | 24/24 | different shape × 8 |
| `data/sweep_items_4` | mirror_box, 4 items, 2 pairs, cross | 24/24 | different shape × 8 |
| `data/sweep_items_8` | mirror_box, 8 items, 2 pairs, cross | 24/24 | different shape × 8 |

### Degraded (scan-like) copy

```
python -m packcheck degrade --dataset data/sample --out data/sample_light --level light --seed 0
```

| | Result |
|---|---|
| Images degraded | 96 |
| Recovered by palette-restore + the unchanged pixel verifier | 81 (27 whole groups) |
| Groups dropped (one or more variants unrecoverable) | g0006, g0010, g0014, g0019, g0030 |
| The raw degraded pixels, checked *without* the restore step | rejected (tested): the gate does not pass noisy images by accident |

Evidence: `evidence/degrade_light_report.json`.

## 2. Recertification (tamper and platform check)

```
python -m packcheck recertify --dataset data/sample
```

This step re-hashes every PNG and runs the verifier again from pixels.

- On Windows: **96/96** hashes match and **96/96** images certify. Evidence: `evidence/recertify.json`.
- Inside a `python:3.13-slim` Linux container with no network: also **96/96**. So rendering and fonts are byte-stable across platforms.
- A test whites out one item area. That image then fails recertification (`test_tampered_image_fails_recertify`).

## 3. Mutation testing: planted faults

```
python -m packcheck faults --per-class 12 --seed 0 --out evidence/faults.json
```

Each fault renders an image that no longer matches the generator's claimed scene and answer. That is exactly the kind of silent label error a dataset factory must never ship.

| Fault class | What it simulates | Detected |
|---|---|---|
| remove_item | an item missing from the image | 12/12 |
| add_item | an extra, unlisted item | 12/12 |
| identity_flip | an item rendered as its mirror twin or another SKU | 12/12 |
| ownership_flip | an item moved to the other shipment, or its tag flipped | 12/12 |
| quantity_change | an order-card quantity off by one | 12/12 |
| stale_answer | correct image, wrong stored answer | 12/12 |
| overlap | two items merged or occluded | 12/12 |
| boundary_or_tag | box: item straddles the border; tag: owner tag missing | 12/12 |
| **Total** | | **96/96** |

During development, the overlap fault first used a 70 px shift. That did not always produce a real overlap, and only 5 of 10 were detected. We kept the *fault* honest rather than weakening the check: the shift is now at least 120 px, which guarantees pixel overlap even for the narrowest part.

## 4. Unit tests

`python -m pytest -q tests` gives **68 passed**. Evidence: `evidence/pytest.txt`.

The tests cover:

- **Grammar:** each chiral twin is a reflection and not a rotation, and the twins' signatures differ.
- **Generator:** for every family × answer, the counterfactual changes the answer, the invariant keeps it, and the global multiset is identical.
- **Certification:** clean images certify at the maximum density (8 items per shipment, 2 mirror pairs).
- **Faults:** every fault class is detected.
- **Strict parser:** 10 cases, including fences, extra keys, duplicate keys and lowercase answers.
- **Payloads:** for all 3 conditions, no hidden field reaches a model payload, and an image is attached only in the `image` condition.
- **Metrics:** the pair metrics are computed correctly.
- **Deadline:** a server that trickles bytes still hits the hard deadline.
- **Property tests (Hypothesis, `tests/test_properties.py`).** Hundreds of random (family, answer, difficulty, seed) draws, derandomized so every machine draws the same cases. For every draw: the counterfactual answer always changes while global counts stay identical; the invariant answer never changes; the oracle agrees with an independent restatement of the matching rule; rotating, moving (tag mode) or re-listing items never changes the answer; any single item edit in a matching shipment breaks the match; rendered pixels alone recover the oracle's answer; the strict parser never crashes and accepts exactly the valid answers; Wilson intervals are valid. Hypothesis also found that `near_miss="cross"` with only one chiral pair has no valid decoy SKU; the generator already refuses it with an error, and a test now pins that behaviour.
- **Offline end-to-end and fault injection (`tests/test_mock_chaos.py`).** The real `evaluate.run` loop against `--provider mock`, no network: a pixel-verifier model scores 100% (image and facts conditions) and abstains with no image; a resumed run never re-rolls a completed answer; HTTP 429 is retried and then succeeds; a persistent 503 exhausts its retries, is recorded as `http_error` (not a wrong answer) and is replanned by `--retry-errors`; a hanging provider hits the hard deadline; malformed output is `format_error`; a provider error object is `provider_error`; a constant guesser never gets a counterfactual pair right; a seeded chaos mix is deterministic and accounts for every row; and a spy confirms no hidden field reaches the mock.
- **Parallel build and manifests (`tests/test_parallel_manifest.py`).** A 3-worker build is byte-identical to a sequential one; manifests record the seed, library versions and the `tasks.jsonl` hash, and never store keys.

## 5. Model findings (first pass)

See `evidence/EVAL_FINDINGS.md` and `evidence/eval_summary.json`. Raw responses are in `runs/`.

| Model | Condition | Accuracy | Counterfactual pairs both correct |
|---|---|---|---|
| gemini-3.5-flash-lite | image | 28.1% | 2/32 |
| gemini-3.5-flash-lite | facts | 81.3% | 19/32 |
| gemini-3.5-flash-lite | no_image | 31.3% | 0/32 |
| nemotron-3.5-super-vl (16k) | image | 67.7% | 18/32 (basic 47/48, mirror 18/48) |
| gemini-3.5-flash | image | 72.9% [0.63–0.81] | 19/32 (basic 48/48, mirror 22/48) |
| gemini-3.5-flash-lite | image, **count-first** | 43.8% | all 54 errors are miscounts; 0 are logic errors |
| nemotron (mirror tasks only) | image, **count-first** | 15/46 (33%) | all 19 wrong answers are miscounts; 0 are logic errors |
| nemotron (scan-like images, basic only) | image | 48/48 | robust to light degradation |
| nemotron, controlled sweep: mirror-twin decoy | image | 8/24 (33%) [0.18–0.53] | 0/8 |
| nemotron, controlled sweep: different-shape decoy | image | 19/24 (79%) [0.60–0.91] | 5/8 |
| nemotron, controlled sweep: 4 / 8 items (different-shape decoy) | image | 17/24 (71%) / 17/24 (71%) | 3/8 / 5/8 |

**Human baseline (same 24-task sheet).** Seven people answered the offline sheet: six outside raters and Sanskriti from our team. Pooled they score **114/168 (68%)**, basic 68/84 vs mirror 46/84. The most careful rater got **24/24**, so every certified label was confirmed by an independent person, and every task was answered correctly by at least one person. On those 24 tasks gemini-3.5-flash and Nemotron each score 16/24 (mirror 4/12 and 5/12). Three rushed sheets (median 0.5–1 s per image) are excluded and kept in `human/answers/excluded/`. Details: `evidence/EVAL_FINDINGS.md`, scores in `evidence/human_baseline.json`.

The **facts vs image** gap shows the difficulty is visual. Reasoning from the same facts as text succeeds.

The decoy knob is causal. In the **controlled sweep** (same seed, family, density and chiral pairs; only the decoy differs), Nemotron scores **33% with a mirror-twin decoy vs 79% with a different-shape decoy** on the same 24 task slots, with non-overlapping 95% CIs. Item count is not: holding the decoy fixed, 4, 6 and 8 items score 71%, 79% and 71% (overlapping CIs). The observational fall with item count (81% → 63% → 57%) was confounded with twin swaps. Details are in `evidence/EVAL_FINDINGS.md`.

## 6. Failure cases (models)

Every case below can be inspected: open `data/sample/images/<task_id>.png` and the matching row in `runs/`.

| Case | Model | What happened |
|---|---|---|
| **"Match" bias** | flash-lite, image | `[]` (neither shipment matches) is the most common true answer, 35/96. The model said `[]` only **2/96** times; it answered `["A"]` 42 times and `["A","B"]` 39 times. It reports a match without checking the per-SKU counts. |
| **Counterfactual blindness** | flash-lite, image | In 19/32 counterfactual pairs it gave the same answer to both images, even though the correct answer differs. Only 2/32 pairs were fully correct. |
| `g0007-co` (mirror_tag) | Nemotron | Answered `["B"]`; the true answer is `[]`. After the ownership swap it no longer reads B as a near miss. |
| `g0007-in` (mirror_tag) | Nemotron | Answered `["A","B"]`; the true answer is `["A"]`. The parts were only re-placed and re-rotated, yet the answer changed. Rotation broke its chirality reading. |
| `g0002-co` (mirror_box) | Nemotron | Answered `[]`; the true answer is `["A"]`. It misread a mirror twin. |
| Budget exhaustion | Nemotron | 6 tasks (4 mirror_tag, 2 mirror_box) used all 16,384 output tokens (`stop_reason=length`) and returned no answer. Scored as `format_error`. |
| Facts condition | flash-lite | 18 errors even from text, 7 of them in mirror_tag. Tag ownership plus four similar SKU names is hard even without perception. |

## 7. Documented manual fixes during development

We list every fix we made by hand, so judges can see what changed and why.

| Issue found | How we found it | Fix |
|---|---|---|
| Pilot SKU names "P/Q" were confused with pentomino letters | Nemotron's reasoning in the pilot | Renamed to neutral letters **H/K** (F-pair) and **D/G** (L-pair) |
| Nemotron returned nothing at 512, then 4,096 tokens | pilot `stop_reason=length` | Mirror runs use a 16,384-token budget; exhaustion is still recorded, not hidden |
| The rule line overflowed the canvas in mirror families | visual review of renders | Split into two lines (ownership rule, mirror rule) |
| The overlap fault caught only 5/10 | fault suite | The 70 px shift did not always create a real overlap. Raised to ≥120 px. The fault was fixed; the check was **not** weakened |
| Verifier took 0.7 s per image | timing | Connected components now run on area crops, not the full canvas: about 0.2 s |
| 24 groups gave unbalanced answers (none 8 / A 8 / B 4 / A+B 4) | `build_report.json` | Regenerated with 32 groups: 8/8/8/8 |
| The leak-guard test flagged the word "owner" in the question text | pytest | The guard now checks JSON field names (`"owner"`), not plain words |
| Gemini/OpenRouter 429 and 503 errors | live runs | Bounded retries (15/45/90 s) for service errors only; a completed answer is never re-rolled |
| A request hung for 75 min even though `timeout=300` was set | Nemotron run (`g0023-co`) | urllib's timeout applies to each socket read, not the whole request. Added a hard wall-clock deadline in `providers.call`, plus a test against a fake trickling server |
| Docker Linux images have no Arial font | design review | Bundled DejaVu fonts; hashes match across Windows and Linux |
