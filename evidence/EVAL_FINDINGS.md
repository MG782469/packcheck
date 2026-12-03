# Model evaluation — first pass (3 Dec 2026)

Dataset: `data/sample` (seed 7). It has 32 groups × 3 variants = 96 certified images, with balanced answers.

Scoring is strict JSON: a wrong format counts as wrong. Raw logs are in `runs/*.jsonl`, and the machine summary is in `evidence/eval_summary.json`.

## Results

| Model | Condition | Tasks | Accuracy | Counterfactual pairs, both correct | Invariant pairs, both correct |
|---|---|---|---|---|---|
| gemini-3.5-flash-lite | image | 96 | **28.1%** | **2 / 32** | 4 / 32 |
| gemini-3.5-flash-lite | facts (text only) | 96 | 81.3% | 19 / 32 | 26 / 32 |
| gemini-3.5-flash-lite | no image | 96 | 31.3% (23 abstained) | 0 / 32 | 7 / 32 |
| nemotron-3.5-super-vl (free), 16k tokens | image | 35* | 77.1% | 7 / 12 | 8 / 11 |

\* Stopped at 35 tasks because the free-tier rate limit was hit (HTTP 429). The run resumes with `--retry-errors`.

## Nemotron by family (image)

| Family | Correct |
|---|---|
| basic_box | 9 / 9 |
| basic_tag | 9 / 9 |
| mirror_box | 7 / 9 |
| mirror_tag | **2 / 8** |

## What this shows

1. **Perception, not reasoning, is the bottleneck.** Flash-lite does the reasoning well from text facts (81%). From the image it scores 28%, which is no better than with no image at all (31%). In 19 of 32 counterfactual pairs it gave the same answer to both images, even though the correct answer differs between them.
2. **Mirror identity is the hardness lever.** Nemotron gets every basic task right (18/18). On mirror_tag it falls to 2/8. Mirror parts combined with tag ownership is the hardest cell.
3. **Reasoning budget exhaustion.** All 5 of Nemotron's format errors are mirror tasks. In each one the model used the full 16,384-token budget (`stop_reason=length`) and returned no answer.
4. **Pair metrics expose guessing.** Flash-lite's 28% per-image accuracy falls to 6% (2/32) when both images of a counterfactual pair must be correct.

## Caveats

- These are small free-tier models, and a single run each at the provider's default temperature.
- The Nemotron run is partial (35 of 96 tasks).
- Stronger models are still to be tested.
