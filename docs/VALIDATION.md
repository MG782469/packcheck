# PackCheck — Validation Evidence

Every number here comes from files in `evidence/` and can be reproduced with the commands shown. The default Docker run, `docker run --rm --network none packcheck`, repeats checks 1, 3 and 4 offline.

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

`python -m pytest -q tests` gives **38 passed**. Evidence: `evidence/pytest.txt`.

The tests cover:

- **Grammar:** each chiral twin is a reflection and not a rotation, and the twins' signatures differ.
- **Generator:** for every family × answer, the counterfactual changes the answer, the invariant keeps it, and the global multiset is identical.
- **Certification:** clean images certify at the maximum density (8 items per shipment, 2 mirror pairs).
- **Faults:** every fault class is detected.
- **Strict parser:** 10 cases, including fences, extra keys, duplicate keys and lowercase answers.
- **Payloads:** for all 3 conditions, no hidden field reaches a model payload, and an image is attached only in the `image` condition.
- **Metrics:** the pair metrics are computed correctly.

## 5. Model findings (first pass)

See `evidence/EVAL_FINDINGS.md` and `evidence/eval_summary.json`. Raw responses are in `runs/`.

| Model | Condition | Accuracy | Counterfactual pairs both correct |
|---|---|---|---|
| gemini-3.5-flash-lite | image | 28.1% | 2/32 |
| gemini-3.5-flash-lite | facts | 81.3% | 19/32 |
| gemini-3.5-flash-lite | no_image | 31.3% | 0/32 |
| nemotron-3.5-super-vl (16k), 35 tasks | image | 77.1% | 7/12 (basic 18/18, mirror_tag 2/8) |

The **facts vs image** gap shows the difficulty is visual. Reasoning from the same facts as text succeeds.
