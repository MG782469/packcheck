# Model evaluation (3–4 Dec 2026)

**Dataset:** `data/sample` (seed 7): 32 groups × 3 variants = 96 certified images, with balanced answers among the originals.

**Scoring:** strict JSON. A wrong format counts as wrong.

**Files:** raw logs in `runs/*.jsonl`, machine summary in `evidence/eval_summary.json`, charts in `evidence/charts/`.

## Results (all 96 tasks, every row assessed)

| Model | Condition | Accuracy | Counterfactual pairs, both correct | Invariant pairs, both correct |
|---|---|---|---|---|
| gemini-3.5-flash-lite | image | **28.1%** | **2 / 32** | 4 / 32 |
| gemini-3.5-flash-lite | facts (text only) | 81.3% | 19 / 32 | 26 / 32 |
| gemini-3.5-flash-lite | no image | 31.3% (23 abstained) | 0 / 32 | 7 / 32 |
| nemotron-3.5-super-vl (free), 16k tokens | image | **67.7%** | 18 / 32 | 18 / 32 |

## Nemotron: where the difficulty comes from

| Knob | Setting | Correct |
|---|---|---|
| **Family** | basic_box | 23 / 24 |
| | basic_tag | 24 / 24 |
| | mirror_box | **11 / 24** |
| | mirror_tag | **7 / 24** |
| **Kind of mismatch** (mirror families; classified from the actual scene) | a different-shape part swapped in | 7 / 9 (78%) |
| | **its mirror twin swapped in** | **7 / 24 (29%)** |
| | both shipments match (no swap at all) | **2 / 10 (20%)** |
| **Items per shipment** (all families; confounded, see the controlled sweep below) | 4 | 29 / 36 (81%) |
| | 6 | 19 / 30 (63%) |
| | 8 | 17 / 30 (57%) |

## Controlled sweep: mirror twin vs different shape (Nemotron)

The knob table above is observational. To test the near-miss knob causally we built two sweep datasets from the **same seed** (101), family (`mirror_box`), density (6 items per shipment) and number of chiral pairs (2). The only difference is the decoy part in a shipment that should not match: its **mirror twin** (`data/sweep_nearmiss_twin`) or a **different shape that is never the twin** (`data/sweep_nearmiss_cross`). Raw logs: `runs/sweep-nearmiss-{twin,cross}-nemotron.jsonl`. Chart: `evidence/charts/nearmiss_knob.png`.

| | Mirror-twin decoy | Different-shape decoy |
|---|---|---|
| **All 24 task slots** (same seed, both runs complete) | **8 / 24 (33%)**, 95% CI 0.18–0.53 | **19 / 24 (79%)**, 95% CI 0.60–0.91 |
| Counterfactual pairs, both correct | **0 / 8** | 5 / 8 |
| True answer `["A","B"]` (nothing swapped at all) | **0 / 4** | 2 / 4 |
| Median output tokens | 6,667 | 7,389 |

What it shows:

- **The near-miss knob is causal.** Holding everything else fixed, swapping in the mirror twin cuts accuracy from 79% to 33% on the same 24 task slots, and the confidence intervals do not overlap.
- With twin decoys Nemotron **never** gets a counterfactual pair fully right (0/8).
- Twins confuse it even when nothing is swapped: when both shipments match, it is right 0 times in 4. Their mere presence makes it report mismatches.
- It is not spending less effort on the twin set (median 6.7k vs 7.4k tokens); it reads the twins wrong.

## Controlled sweep: items per shipment (Nemotron)

Same seed (101), family (`mirror_box`), chiral pairs (2) and **different-shape** decoy; only the number of items per shipment changes (`data/sweep_items_4`, `data/sweep_nearmiss_cross` for 6, `data/sweep_items_8`). Raw logs: `runs/sweep-items{4,8}-nemotron.jsonl`.

| Items per shipment | Correct | 95% CI | Counterfactual pairs both correct |
|---|---|---|---|
| 4 | 17 / 24 (71%) | 0.51–0.85 | 3 / 8 |
| 6 | 19 / 24 (79%) | 0.60–0.91 | 5 / 8 |
| 8 | 17 / 24 (71%) | 0.51–0.85 | 5 / 8 |

What it shows: **density alone barely moves accuracy** once everything else is held fixed; the intervals overlap almost completely. The observational 81% → 63% → 57% trend in the knob table above was confounded: denser scenes in the main sample also had more mirror-twin swaps. The decoy type is the real dial.

**Cost of the mirror tasks:**

| | Basic | Mirror |
|---|---|---|
| Median output tokens | 1,233 | **10,365** |
| Median latency | 13 s | **98 s** |

## What this shows

1. **Perception, not reasoning, is the bottleneck.** Flash-lite reasons well from text facts (81%). From the image it scores 28%, no better than with no image at all (31%). In 19 of 32 counterfactual pairs it gave the same answer to both images, even though the correct answers differ. With the count-first prompt, every wrong answer traces to wrong counts and none to bad logic, for flash-lite (54 of 54) and for Nemotron on mirror tasks (19 of 19).
2. **Mirror identity is the main difficulty knob.** Nemotron gets basic tasks right 47/48 times (98%). With mirror parts it drops to 18/48 (38%).
3. **The decoy type is the difficulty dial; density is not:**
   - A mirror-twin swap is much harder than a different-shape swap: 33% vs 79% in the controlled sweep (29% vs 78% observationally). Even when *both* shipments match, Nemotron is right only 2 times in 10: it misreads twins and reports mismatches that aren't there.
   - Item count looked like a knob observationally (81% → 63% → 57%), but the controlled sweep shows it barely matters on its own (71% / 79% / 71%). We report this as a negative result rather than drop it.

   So the generator can be dialled to a target difficulty through the decoy, and we know which knob does not work.
4. **Mirror tasks make a reasoning model think about 8× longer and still fail.** All 6 of Nemotron's format errors are mirror tasks. In each one it used the full 16,384-token budget (`stop_reason=length`) and returned no answer.
5. **"Match" bias in the small model.** `[]` ("neither shipment matches") is the most common true answer (35/96). Flash-lite said `[]` only 2/96 times. Nemotron said it 32/96 times, close to the true rate, so this bias belongs to the small model, not to the task.
6. **Pair metrics expose guessing.** Flash-lite's 28% per-image accuracy falls to 6% (2/32) when both images of a counterfactual pair must be correct. Nemotron keeps 18/32.

## Stronger model: gemini-3.5-flash (served as gemini-3.6-flash), all 96 tasks

The free tier allows **20 requests per day per project** for this model, so the run was spread over several quota windows (resumable, no task asked twice). **All 96 tasks are assessed**, with 0 service failures left. Raw log: `runs/gemini35flash-image.jsonl`.

| | Correct | 95% CI | Median thinking tokens |
|---|---|---|---|
| **All assessed** | **70 / 96 (73%)** | 0.63–0.81 | |
| Basic (box + tag) | **48 / 48** | 0.93–1.0 | 828 |
| Mirror (box + tag) | **22 / 48** | 0.33–0.60 | **11,945** (14× more) |
| …mirror_box | 10 / 24 | | |
| …mirror_tag | 12 / 24 | | |

| Pair metric | Result |
|---|---|
| Counterfactual pairs, both correct | 19 / 32 |
| Invariant pairs, both correct | 18 / 32 |

What it shows:

- A stronger, thinking model has the **same failure pattern** as Nemotron: perfect on basic tasks (48/48), below a coin flip on mirror tasks (22/48), with 14× more reasoning spent on them.
- All 4 format errors are mirror tasks. One ran out of its 16,384-token budget (`MAX_TOKENS`); the other three stopped without a valid JSON answer.
- Its mirror errors go both ways. Sometimes it reports a match that is not there (e.g. `g0006-or`: true `["A"]`, answered `["A","B"]`). Sometimes it misses a real match (e.g. `g0014-or`: true `["A","B"]`, answered `["A"]`). This is not a simple answer bias.
- It fails `g0003-co`, the same task flash-lite gets wrong. Here it answered `[]`; the true answer is `["A","B"]`.

## Robustness: scan-like images

Nemotron on `data/sample_light`, basic families only (all 16 basic groups survived degradation, 48 images): **48 / 48 correct** (95% CI 0.93–1.0). On clean images the same tasks score 47/48.

The light degradation therefore does not hurt basic perception. This also shows that the mirror-task failures above are not caused by image quality.

## Count-first: perception vs reasoning, measured directly

`--prompt-style count_first` makes the model report what it sees, per shipment and per SKU, before it answers. We score those counts against the truth.

Model: gemini-3.5-flash-lite, image condition, 96 tasks (`runs/flashlite-image-countfirst.jsonl`).

| | Result |
|---|---|
| Accuracy | **43.8%** (vs 28.1% with the standard prompt) |
| Answers that follow logically from the model's *own* counts | **92 / 96** |
| Wrong answers | 54 |
| …of which the counts were wrong (**perception**) | **54** |
| …of which the counts were right but the answer was wrong (**reasoning**) | **0** |

Counts exactly right, by family:

| Family | Counts exactly right |
|---|---|
| basic_box | 17 / 24 |
| basic_tag | **2 / 24** |
| mirror_box | **1 / 24** |
| mirror_tag | 4 / 24 |

How the counts go wrong, per shipment:

| | Shipments |
|---|---|
| Counts correct | 78 |
| Right total, wrong SKU mix | **71** |
| Wrong total | 43 |

**What it means:**

- Every wrong answer comes from misreading the image. None comes from bad logic.
- The model usually counts *how many* parts a shipment has correctly. It fails at *which* SKU each part is (mirror twins) and *who owns* it (tags).
- Asking for counts also removes the "match" bias: `[]` is now answered 29 times, against 2 with the standard prompt.

### Same test on a reasoning model: Nemotron, mirror tasks

Model: nemotron-3.5-super-vl, image condition, count-first, the 48 mirror tasks (`runs/nemotron-image-countfirst.jsonl`). 46 of 48 were assessed; 2 hit repeated HTTP 429 on the free tier and are left out.

| | Result |
|---|---|
| Accuracy | 15 / 46 (33%), 95% CI 0.21–0.47 (standard prompt on the same 46: 17 / 46, 37%) |
| Answered at all | 34 / 46 (12 used the full 16,384-token budget and returned nothing) |
| Answers that follow logically from the model's *own* counts | **34 / 34** |
| Counts exactly right | **4 / 34** |
| Wrong answers | 19 |
| …of which the counts were wrong (**perception**) | **19** |
| …of which the counts were right but the answer was wrong (**reasoning**) | **0** |

**What it means:** the stronger reasoning model fails the same way as flash-lite. Its logic is always consistent with what it thinks it sees; what it sees is wrong. Asking it to count first does not help on mirror tasks (33% vs 37%).

## Human baseline: 7 people, the same 24 tasks

`human-sheet` builds one offline HTML sheet with 24 certified tasks (one per group, 6 per family, no answers inside). Each person answers on their own phone or laptop and sends back a JSON file; `human-score` checks every image hash and grades it. Answer files: `human/answers/`. Scores: `evidence/human_baseline.json`.

Seven people took part: six outside raters (R1–R5 and R7, names withheld) and **Sanskriti, a member of our team (R6)**. Sanskriti is listed separately because she knows the task rules from building the project. She had not seen the answer key, and including her lowers the pooled score rather than raising it.

| Rater | Correct | Basic | Mirror | Median seconds per image |
|---|---|---|---|---|
| R1 | 11 / 24 | 8 / 12 | 3 / 12 | 8.8 |
| R2 | **24 / 24** | 12 / 12 | **12 / 12** | 39.1 |
| R3 | 16 / 24 | 11 / 12 | 5 / 12 | 16.1 |
| R4 | 18 / 24 | 10 / 12 | 8 / 12 | 11.9 |
| R5 | 18 / 24 | 10 / 12 | 8 / 12 | 22.3 |
| R6 Sanskriti (team) | 13 / 24 | 9 / 12 | 4 / 12 | 9.2 |
| R7 | 14 / 24 | 8 / 12 | 6 / 12 | 7.2 |
| **All 7, pooled** | **114 / 168 (68%)**, CI 0.60–0.74 | **68 / 84 (81%)** | **46 / 84 (55%)** | |
| Majority vote of the 7 | **19 / 24** | | | |

The same 24 tasks, answered by the models (taken from the full runs above):

| Answerer | Correct | Basic | Mirror |
|---|---|---|---|
| Best person (R2) | **24 / 24** | 12 / 12 | 12 / 12 |
| Majority vote, 7 people | 19 / 24 | | |
| Median person | 16 / 24 | | |
| gemini-3.5-flash | 16 / 24 | 12 / 12 | 4 / 12 |
| nemotron-3.5-super-vl | 16 / 24 | 11 / 12 | 5 / 12 |
| gemini-3.5-flash-lite | 5 / 24 | 4 / 12 | 1 / 12 |
| gemini-3.5-flash-lite, no image | 10 / 24 | | |

What it shows:

- **Every task is solvable from the image.** One careful person (R2, about 39 s per image) got all 24 right, and every task was answered correctly by at least one person. An independent human agreeing with all 24 certified labels is extra evidence that the labels are right.
- **Mirror parts are hard for people too.** Pooled, people score 81% on basic tasks and 55% on mirror tasks. Six of the seven did better on basic than on mirror. The difficulty knob is real, not a quirk of one model.
- **Where models and people differ.** On basic tasks the two thinking models match or beat the average person (12/12 and 11/12 vs 81%). On mirror tasks people do better (55% vs 33–42%), and the best person gets 12/12. Time helps people: the slowest, most careful rater was the only perfect one. Overall, the median person (16/24) ties both thinking models; the gap is in which tasks each gets wrong. The models already spend 8–14× more tokens on mirror tasks and still fail most of them.
- **g0003-co**, the task every model got wrong, was answered correctly by 2 of 7 people.
- Variants: people got 52/70 counterfactual, 21/35 original and 41/63 invariant images right (the sheet holds one variant per group).

**Excluded sheets.** Three more sheets were returned but are not counted (`human/answers/excluded/`). Their median time was 0.5, 1.0 and 0.6 s per image, far too fast to read two order cards and 8–12 parts; they scored 7/24, 5/24 and 9/24, around the chance level of a 4-way guess. The third (X3) also answers in fixed blocks (four "none", then four "A", then "B", then "A+B"), a clicking pattern rather than reading. One of them came from the same person as R3, whose second, careful attempt (median 16 s) is the one counted. The sheet shows no answers, so the first attempt gave no feedback.

## Caveats

- Free-tier models only, one run each, at the provider's default temperature. gemini-3.5-flash needed several days of its 20-requests-per-day free quota to cover all 96 tasks.
- The knob comparisons above are observational, with 9–36 tasks per cell. The `near_miss` setting alone is not a clean label: with only one chiral pair, "other" can only be the twin. We therefore classify each scene by its actual swap, and we built **controlled sweeps** that hold every other knob fixed (`data/sweep_*`, see `docs/VALIDATION.md`). Both controlled sweeps are reported above and are complete (24 tasks each). Nemotron count-first is assessed on 46 of 48 mirror tasks (2 repeated HTTP 429).
- One Nemotron request (`g0023-co`) was re-run after a stalled connection. Only the final answer counts; the stall itself was a service failure, not a model answer.
- The human baseline is small: 7 people, 24 tasks each, no time limit, unpaid, on their own devices (R3 counted on a second attempt, see above). Treat it as a sanity check on solvability and difficulty, not a precise human score.
- Paid frontier models (GPT, Claude, Gemini Pro) have not been tested. The adapters for them are ready (one command each).
