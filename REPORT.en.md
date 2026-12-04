# Can a small model rescue the "dark memories" of a large one?

**Report on Experiment 5 · Milestones 1 to 6 · November 30, 2026**
· [Versión en español](REPORT.md)

This experiment builds on [*Plato's Key*](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key)
(Hazy Research, Stanford) and tests an application the article does not explore: using a **small** model as
a cheap patch so that a **large** one recovers facts it has stored but fails to say.

## Summary

- **The article's transfer result reproduces.** Across five model pairs, another model's rotated key makes
  the recipient give another subject's answer in 25–51% of cases (the article: 34–46%), with controls
  below 1%.
- **Rescue with a small donor does not beat the controls.** With 1.5B and 2B donors, the donor key recovers
  1.8–1.9% of the recipient's failures, the same as shaking the key with noise (1.4–1.7%).
- **With larger donors there is a real but small effect.** With a 3B donor the advantage over noise is
  +0.5 points (95% CI [+0.1, +1.0]); with a 7B donor, +0.7 [+0.2, +1.2].
- **Rescue happens almost only where the donor knows the fact.** There the key recovers 17–27% of the
  failures. Where the donor does not know it, the key is indistinguishable from noise in every pair.
- **Asking the same recipient in a different way rescues far more.** A paraphrase recovers 6–13% of the
  failures and three in-context examples (3-shot) recover 9–14%, with no second model.
- **A 14B recipient does not change the picture** (section 8). With an 8B donor from another family the
  advantage over noise is +0.8 points [+0.3, +1.4], the largest observed; with a 7B donor from the same
  family there is no advantage (−0.4 [−0.8, +0.0]).
- **Conclusion.** The idea of a small donor as a cheap patch does not hold under these conditions: the
  small model knows very few of the facts the large one fails (3–6% of the failures), and even on those
  the key works about one time in five.

## 1. Question and hypotheses

The article shows that recalling a fact depends on the hidden state at the last subject token (the "key"),
and that a rotation plus a global scale is enough to translate that key between models. With it, the
article recovers 18% of a recipient's "dark memories", using donors of comparable size.

The question here: **does it work with a donor much smaller than the recipient?** If so, it would be a
cheap patch at answer time. The hypotheses were fixed before running anything:

| | Hypothesis |
|---|---|
| H1 | A small donor rescues a fraction of the recipient's failures clearly above every control, including noise |
| H2 | Intervening only when a gate signals doubt, the net gain is positive and significant at an extra cost below 10% |
| H3 | Rescue happens even when the donor does not know the fact |

## 2. Method

**Data.** 12,208 facts from 16 relations and 10,068 subjects, taken from PopQA. Splits are by subject:
6,142 facts to fit the map (`fit`), 1,242 to choose layers (`val`) and 4,824 to measure (`test`).

**Prompts and grading.** One declarative template per relation (`"The capital of {subject} is"`). Greedy
decoding of 8 tokens; an answer counts if the normalized generation starts with the answer or an alias, at
a word boundary.

**Key and map.** The key is the residual stream at the last subject token. The map is
`ẑ_B = μ_B + s·R·(z_A − μ_A)`, with `R` from orthogonal Procrustes and `s` a global scale, fitted on up to
4,000 `fit` facts. Layers `(ℓ_A, ℓ_B)` are chosen between 10% and 50% of depth, every two layers, by
maximizing transfer accuracy on `val`.

**Two protocols.**

- *Transfer* (replication of the article): the recipient gets the prompt for subject X with the donor's
  mapped key for another subject Y of the same relation. Success if it gives Y's answer.
- *Rescue* (the new part): on a question the recipient fails, it gets the donor's mapped key for the
  **same** subject. Success if it now answers correctly. An oracle gate is used, which intervenes exactly
  on the real failures: it is the ceiling for any gate.

**Controls**, each with 5 seeds: a random rotation with the same scale, a rotation fitted on shuffled
correspondences, and isotropic noise with the same norm as the change the donor key produces. The noise
control is the decisive one: it rules out that shaking the key is enough. A fourth, no-patch control
repeats the base run in the same batches to measure numerical noise.

**Pairs.** All are base models.

| Pair | Donor | Recipient | Type |
|---|---|---|---|
| P1 | Qwen2.5-1.5B | Qwen2.5-7B | Same family; used in the article |
| P3 | Qwen2.5-1.5B | Llama-3.1-8B | Cross-family |
| P4 | Granite-3.1-2B | Gemma-2-9B | Cross-family |
| P2 | Llama-3.2-3B | Llama-3.1-8B | Same family |
| Ref | Mistral-7B-v0.3 | Llama-3.1-8B | Same size; reference |

**Statistics.** 95% confidence intervals by bootstrap resampling subjects (1,000 replicates). Comparisons
between the donor key and a control are paired by question.

**Decisions that depart from the original plan.** The first three were taken on the toy pair
(Qwen 0.5B → 1.5B), before running the pairs in this report; the fourth, after the rescue results:

1. The map is fitted on all `fit` facts, not only those both models know. With small models that left
   340–1,031 facts, fewer than the model widths, and transfer was worse (in P1, 30.0% versus 36.7%).
2. In transfer, subject Y never has a default answer of its relation (the most frequent one in the
   dataset, or one the recipient gives on ≥ 5% of the questions). Without this, the controls scored 3–7%
   by base rate.
3. In the layer sweep each `val` fact is used with 3 subjects Y.
4. The gates (H2) were not run: the oracle already gives their ceiling.

## 3. Results

### 3.1 Transfer reproduces

| Pair | Layers (ℓ_A, ℓ_B) | Swaps | Rotated key | Self-swap | Random rot. | Shuffled rot. | Retention |
|---|---|---|---|---|---|---|---|
| P1 · Qwen 1.5B → Qwen 7B | (11, 9) | 360 | 36.7% [32.2, 41.8] | 60.3% | 0.1% | 0.2% | 61% |
| P3 · Qwen 1.5B → Llama 8B | (9, 8) | 391 | 41.2% [36.7, 46.0] | 62.9% | 0.5% | 0.8% | 65% |
| P4 · Granite 2B → Gemma 9B | (10, 7) | 402 | 24.6% [20.6, 29.0] | 62.2% | 0.1% | 0.3% | 40% |
| P2 · Llama 3B → Llama 8B | (9, 8) | 658 | 51.2% [47.5, 55.1] | 57.4% | 0.6% | 0.3% | 89% |
| Ref · Mistral 7B → Llama 8B | (8, 6) | 728 | 38.0% [34.6, 41.8] | 56.7% | 0.5% | 0.4% | 67% |

![Transfer by pair](results/report/en/fig_transfer_by_pair.png)

The article reports a median of 41% (range 34–46%), 55% with the recipient's own key, and controls
≤ 2.2%. Four of the five pairs fall in that range or above; P4 falls below. For P1 the article gives 43%
transfer and 65% self-swap; here, 36.7% and 60.3%. P2 and P5 are also in the article: for P2 it gives 45%
and 53% (here, 51.2% and 57.4%) and for P5, 45% and 65% (here, 39.4% and 67.2%; section 8).

In P1 the sport relation contributes 55 swaps with 0% transfer and 1.8% self-swap: the subjects are teams
whose name already states the sport ("Birmingham City F.C."), and the model reads it from the name. Without
that relation P1 gives 43.3% [37.6, 49.2]; this is an analysis made after seeing the data.

### 3.2 Rescue: small, and only with the larger donors

| Pair | Failures | Donor key | Random rot. | Shuffled rot. | Noise | No patch | Donor − noise (points) |
|---|---|---|---|---|---|---|---|
| P1 · Qwen 1.5B → Qwen 7B | 4,183 | 1.8% (77) | 2.0% | 1.9% | 1.7% | 0.14% | +0.1 [−0.3, +0.5] |
| P3 · Qwen 1.5B → Llama 8B | 3,716 | 1.9% (72) | 1.4% | 1.4% | 1.7% | 0.11% | +0.2 [−0.2, +0.6] |
| P4 · Granite 2B → Gemma 9B | 3,931 | 1.8% (69) | 1.0% | 0.9% | 1.4% | 0.00% | +0.3 [−0.1, +0.7] |
| P2 · Llama 3B → Llama 8B | 3,716 | 2.1% (78) | 1.4% | 1.5% | 1.6% | 0.11% | **+0.5** [+0.1, +1.0] |
| Ref · Mistral 7B → Llama 8B | 3,716 | 2.7% (102) | 1.4% | 1.6% | 2.0% | 0.11% | **+0.7** [+0.2, +1.2] |

![Advantage of the donor key over the noise control](results/report/en/fig_advantage_over_noise.png)

- **H1 does not hold for small donors.** With 1.5B and 2B donors the donor key does not beat the noise
  control. It does with the 3B and the 7B donor, by 0.5 and 0.7 points: about 20 to 27 questions out of
  3,716.
- **The advantage grows with donor size**, from +0.1 to +0.7 points.
- **Shaking the key already rescues 1.4–2.0%.** This is not numerical noise: repeating the run with no
  patch recovers between 0 and 6 failures per model (≤ 0.14%).
- **Always intervening hurts.** Putting the donor key into every question breaks between 25% and 49% of
  the questions the recipient was getting right.

### 3.3 Rescue happens where the donor knows the fact

| Pair | The donor | Failures | Donor key | Random rot. | Shuffled rot. | Noise | Donor − noise (points) |
|---|---|---|---|---|---|---|---|
| P1 | knows | 184 | 19.0% | 19.6% | 20.3% | 15.1% | +3.9 [−1.7, +9.4] |
| P1 | does not know | 3,999 | 1.1% | 1.2% | 1.1% | 1.1% | −0.1 [−0.4, +0.2] |
| P3 | knows | 150 | 27.3% | 17.7% | 16.8% | 10.5% | +16.8 [+10.5, +23.5] |
| P3 | does not know | 3,566 | 0.9% | 0.7% | 0.8% | 1.4% | −0.5 [−0.8, −0.2] |
| P4 | knows | 150 | 17.3% | 3.6% | 3.6% | 12.9% | +4.4 [−1.5, +10.9] |
| P4 | does not know | 3,781 | 1.1% | 0.9% | 0.8% | 1.0% | +0.1 [−0.2, +0.4] |
| P2 | knows | 111 | 23.4% | 7.9% | 8.8% | 16.0% | +7.4 [−0.2, +15.9] |
| P2 | does not know | 3,605 | 1.4% | 1.2% | 1.3% | 1.1% | +0.3 [−0.0, +0.7] |
| Ref | knows | 231 | 21.2% | 7.7% | 7.9% | 11.1% | +10.1 [+5.0, +15.2] |
| Ref | does not know | 3,485 | 1.5% | 1.0% | 1.2% | 1.4% | +0.1 [−0.3, +0.5] |

- **H3 does not hold.** Where the donor does not know the fact, its key rescues the same as noise in all
  five pairs. What transfers is the donor's knowledge, not just a well-formed key.
- **Where the donor knows, the key recovers 17–27% of the failures.** The rate is similar across pairs; it
  does not improve with donor size.
- **What limits total rescue is the size of that subset:** the donor knows between 111 and 231 of the
  ~3,700–4,200 facts the recipient fails (3–6%).

**The controls also rescue a lot in that subset.** Facts a small model knows tend to have the default
answer of their relation ("United States of America" for country); a broken key makes the recipient give
that answer and be right by base rate. Removing the questions with a default answer (post hoc analysis),
the rotation controls drop to 1–8% in three pairs (P4, P2 and Ref); in P1 and P3 they stay at 13–17%:

| Pair | Failures (donor knows, non-default answer) | Donor key | Random rot. | Shuffled rot. | Noise | Donor − noise (points) |
|---|---|---|---|---|---|---|
| P1 | 87 | 12.6% | 16.6% | 15.6% | 11.7% | +0.9 [−6.9, +8.8] |
| P3 | 48 | 35.4% | 16.7% | 13.3% | 15.0% | +20.4 [+7.1, +34.6] |
| P4 | 105 | 16.2% | 1.3% | 1.1% | 10.1% | +6.1 [−1.4, +13.8] |
| P2 | 76 | 25.0% | 6.6% | 7.9% | 15.8% | +9.2 [+0.2, +19.3] |
| Ref | 167 | 23.4% | 4.3% | 4.3% | 11.0% | +12.3 [+5.6, +19.1] |

The noise control still recovers 10–16%: these are facts the recipient almost knows, and perturbing the
key is enough to unlock part of them.

### 3.4 Dark memories

Following the article, a recipient failure is a dark memory if it passes at least one of three tests: it
is answered correctly with 3 in-context examples, it is answered correctly with a paraphrase, or the
correct answer ranks first among up to 50 candidates of the same relation.

| Recipient | Accuracy | Failures | 3-shot | Paraphrase | 1st among ≤ 50 | Dark memories |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | 13.3% | 4,183 | 8.6% | 9.1% | 21.2% | 25.8% (1,081) |
| Llama-3.1-8B | 23.0% | 3,716 | 13.8% | 6.1% | 28.5% | 34.3% (1,275) |
| Gemma-2-9B | 18.5% | 3,931 | 13.8% | 13.0% | 25.1% | 32.4% (1,272) |

Between a quarter and a third of the failures are dark memories. The article reports 56%, but on a
different set: failures where the donor is correct.

| Pair | Dark memories | Donor key | Noise | Donor − noise (points) | Dark, donor knows | Donor key | Noise | Donor − noise (points) |
|---|---|---|---|---|---|---|---|---|
| P1 | 1,081 | 5.8% | 5.2% | +0.6 [−0.6, +1.9] | 145 | 22.1% | 16.8% | +5.2 [−1.8, +11.7] |
| P3 | 1,275 | 4.5% | 4.4% | +0.1 [−1.0, +1.2] | 105 | 29.5% | 12.4% | +17.1 [+8.7, +25.1] |
| P4 | 1,272 | 4.6% | 3.9% | +0.8 [−0.4, +1.9] | 135 | 18.5% | 13.8% | +4.7 [−1.7, +11.2] |
| P2 | 1,275 | 5.1% | 3.9% | +1.2 [+0.1, +2.3] | 95 | 22.1% | 16.0% | +6.1 [−1.7, +14.9] |
| Ref | 1,275 | 6.9% | 5.2% | +1.7 [+0.4, +3.1] | 180 | 23.9% | 12.8% | +11.1 [+5.0, +17.3] |

- **On the set comparable to the article's** (dark memories where the donor knows), the donor key recovers
  18–30%. The article reports 18%, so the magnitude matches.
- **The difference is in the controls.** The article reports that none exceeds 1.1%; here the noise
  control recovers 12–17% of those same memories, and the rotations between 3% and 21%. The article does
  not publish code or details of its controls, so I cannot say what explains the gap.
- **Dark memories are fragile in general:** almost everything any condition rescues, noise included, falls
  among them. Of the donor key's rescues, between 79% and 86% are dark memories.

### 3.5 Donor-free competitors rescue far more

![Rescue by each method](results/report/en/fig_rescue_vs_competitors.png)

| Pair | Failures | Donor key | Paraphrase | 3-shot | Donor-key rescues | …also achieved by paraphrase or 3-shot |
|---|---|---|---|---|---|---|
| P1 | 4,183 | 1.8% | 9.1% | 8.6% | 77 | 53 |
| P3 | 3,716 | 1.9% | 6.1% | 13.8% | 72 | 42 |
| P4 | 3,931 | 1.8% | 13.0% | 13.8% | 69 | 52 |
| P2 | 3,716 | 2.1% | 6.1% | 13.8% | 78 | 44 |
| Ref | 3,716 | 2.7% | 6.1% | 13.8% | 102 | 62 |

- **Asking the same recipient again recovers many more failures:** the better of the two competitors
  rescues between 5 and 8 times what the donor key does, with no second model in memory.
- **More than half of what the key rescues is also rescued by the competitors** (56–75%). What it adds
  exclusively is between 17 and 40 questions per pair, under 1.1% of the failures.
- **The competitors cannot be used all the time either:** applied to every question they break between
  15% and 48% of the correct answers. They need a gate just as the key does.

### 3.6 Cost

Extra cost is computed with the plan's analytic model (compute proportional to prompt tokens × parameters
× fraction of layers traversed), under the oracle gate.

| Pair | Questions intervened | Extra cost, donor key | Δ accuracy, donor key | Δ accuracy, paraphrase | Δ accuracy, 3-shot |
|---|---|---|---|---|---|
| P1 | 86.7% | 23.9% | +1.6 | +7.9 | +7.4 |
| P3 | 77.0% | 22.2% | +1.5 | +4.7 | +10.7 |
| P4 | 81.5% | 27.6% | +1.4 | +10.6 | +11.2 |
| P2 | 77.0% | 25.5% | +1.6 | +4.7 | +10.7 |
| Ref | 77.0% | 33.0% | +2.1 | +4.7 | +10.7 |

- **The ceiling for H2 falls outside the criterion.** With a perfect gate, accuracy rises 1.4–2.1 points
  at 22–33% extra cost; the criterion asked for less than 10%. The cost is high because the recipient
  fails about 80% of the questions.
- **The donor key is cheaper per intervention than the competitors.** It costs between 0.28 and 0.43 of a
  recipient pass; the paraphrase uses a prompt 1.6 times longer and 3-shot one 5.0 times longer. But that
  cost advantage does not make up for it: almost everything the key rescues is rescued by noise as well.

## 4. Evaluation against the success criterion

The criterion was fixed before running.

| Level | Criterion | Result |
|---|---|---|
| Minimum | Rescue clearly above every control, including noise | **Only in P2 and Ref** (3B and 7B donors), by 0.5–0.7 points. Not with 1.5B and 2B donors |
| Good | Positive, significant net gain at extra cost < 10% | **Not met.** Not even with a perfect gate: +1.4 to +2.1 points at 22–33% cost |
| Very good | Beats paraphrase or 3-shot, or rescues when the donor does not know | **Not met.** The best competitor recovers 5–8 times more, and without the donor's knowledge there is no rescue |

## 5. What explains the result

Two numbers that are nearly constant across pairs account for everything:

1. **When the donor knows the fact, its key rescues it about one time in five** (17–27%).
2. **The donor knows few of the facts the recipient fails** (3–6%), because a smaller model mostly knows
   a subset of what the large one knows.

The rescue attributable to the donor is roughly the product: about 1% of the failures, the same order as
what randomly perturbing the key rescues. A larger donor raises the second number, which is why the
advantage grows with size; but then it stops being a cheap patch.

## 6. Limitations

- **Low base accuracy.** The recipients get 13–23% of the facts right: PopQA has many unpopular entities
  and relations whose answers are proper names (director, screenwriter) that these models barely know.
  There are many failures, but few where the donor does know.
- **One template per relation, one position, one layer.** The key is read and written at the last subject
  token, at one layer per model.
- **Layers were chosen by transfer**, not by rescue rate. Re-choosing them might improve rescue; this was
  not tested.
- **Half precision.** In bfloat16, putting the recipient's own key back does not reproduce the base run
  100% (87–96% of generations identical), because the keys were read in other batches. The no-patch
  control shows the effect on correctness is negligible (≤ 0.14% of the failures).
- **P1 behaves differently:** it shows no effect even where the donor knows the fact. I have no
  explanation.
- **Three analyses were made after seeing the data** and are marked as such: excluding the sport relation
  in P1, the breakdown by default answer, and the overlap with the competitors.
- **The gates (H2) were not run**, only their ceiling.
- **Differences from the article that I cannot close.** It does not publish code, templates, grading, or
  the pairs used in the dark-memory experiment. Here Mistral is v0.3 and Gemma-2 runs with `eager`
  attention.

## 7. What comes next

- **Re-choosing layers by rescue rate** on `val`.
- **Intervening only where the donor is confident.** The effect lives where the donor knows the fact; a
  donor-side gate would target the factor that limits it most.

## 8. Expansion: a 14B recipient

After the main report, two pairs were run with Qwen2.5-14B as recipient and a donor about half its size,
under the same protocol (only the 4,000-fact map) plus the no-patch control.

| Pair | Transfer | Self-swap | Failures | Donor key | Random rot. | Shuffled rot. | Noise | No patch | Donor − noise (points) |
|---|---|---|---|---|---|---|---|---|---|
| P5 · Qwen 7B → Qwen 14B | 39.4% [35.0, 43.9] | 67.2% | 4,053 | 1.7% (67) | 1.4% | 1.3% | 2.0% | 0.35% | −0.4 [−0.8, +0.0] |
| P6 · Llama 8B → Qwen 14B | 33.4% [29.8, 37.3] | 61.9% | 4,053 | 3.0% (120) | 1.4% | 1.4% | 2.1% | 0.35% | **+0.8** [+0.3, +1.4] |

![Advantage over noise in the seven pairs](results/report/en/fig_advantage_over_noise_with_14b.png)

| Pair | The donor | Failures | Donor key | Random rot. | Shuffled rot. | Noise | Donor − noise (points) |
|---|---|---|---|---|---|---|---|
| P5 | knows | 205 | 15.6% | 7.7% | 9.1% | 13.4% | +2.2 [−2.6, +6.8] |
| P5 | does not know | 3,848 | 0.9% | 1.0% | 0.9% | 1.4% | −0.5 [−0.8, −0.2] |
| P6 | knows | 498 | 14.3% | 5.1% | 4.9% | 9.2% | +5.1 [+1.9, +8.6] |
| P6 | does not know | 3,555 | 1.4% | 0.9% | 0.9% | 1.1% | +0.2 [−0.1, +0.6] |

- **Transfer also reproduces with the 14B recipient:** 33–39%, with controls ≤ 0.4%.
- **P6 gives the largest advantage observed, +0.8 points, and it is still small:** 120 rescues versus 86
  for noise, out of 4,053 failures.
- **P6 improves because its donor knows more of what the recipient fails:** 498 of the failures (12.3%),
  versus 3–6% in the other pairs. Llama-3.1-8B has about half the parameters of Qwen2.5-14B, but gets
  more facts of this set right (22.8% versus 16.0% on `test`).
- **P5 shows no advantage**, not even where the donor knows the fact. The same happened in P1, the other
  Qwen-to-Qwen pair. It is not a general "same family" effect: P2, Llama to Llama, does show an advantage.
  I have no explanation.
- **H3 still does not hold:** where the donor does not know, its key does not beat noise.
- **Where the donor knows, the key recovers 14–16%,** less than the 17–27% of the first five pairs.
- **The competitors remain far ahead:** on this recipient the paraphrase recovers 10.8% of the failures
  and 3-shot 12.6%. 31.4% of its failures (1,271) are dark memories.
- **Cost with a perfect gate:** +1.4 accuracy points at 32.4% extra cost in P5, and +2.5 at 26.8% in P6.

Putting the seven pairs together, the advantage is not ordered by donor size alone, nor by how many
failures the donor knows alone:

| Pair | Donor accuracy | Recipient accuracy | Failures the donor knows | Rescue there: donor key / noise | Donor − noise, all failures (points) |
|---|---|---|---|---|---|
| P1 · Qwen 1.5B → Qwen 7B | 11.3% | 13.3% | 184 (4.4%) | 19.0% / 15.1% | +0.1 [−0.3, +0.5] |
| P3 · Qwen 1.5B → Llama 8B | 11.3% | 23.0% | 150 (4.0%) | 27.3% / 10.5% | +0.2 [−0.2, +0.6] |
| P4 · Granite 2B → Gemma 9B | 11.8% | 18.5% | 150 (3.8%) | 17.3% / 12.9% | +0.3 [−0.1, +0.7] |
| P2 · Llama 3B → Llama 8B | 16.0% | 23.0% | 111 (3.0%) | 23.4% / 16.0% | +0.5 [+0.1, +1.0] |
| Ref · Mistral 7B → Llama 8B | 19.9% | 23.0% | 231 (6.2%) | 21.2% / 11.1% | +0.7 [+0.2, +1.2] |
| P5 · Qwen 7B → Qwen 14B | 13.4% | 16.0% | 205 (5.1%) | 15.6% / 13.4% | −0.4 [−0.8, +0.0] |
| P6 · Llama 8B → Qwen 14B | 22.8% | 16.0% | 498 (12.3%) | 14.3% / 9.2% | +0.8 [+0.3, +1.4] |

The report's conclusion does not change: even in the best case, the donor key adds less than one point
over noise, and the donor-free competitors recover several times more.

A limitation specific to this run: in P5 the layer chosen for the donor (13 of 28) is the last one in the
grid, so the optimum could lie higher.

## 9. Reproducibility

Code, data and per-question results are in this repository. The code comments are in English; the README
and the run logs are in Spanish.

| Milestone | What | Hardware | Compute | Commit | Results |
|---|---|---|---|---|---|
| H1 | Toy pipeline (Qwen 0.5B → 1.5B) | Tesla T4, float16 | 11 min | `de76bd9` | `results/h1/` |
| H2 | Transfer on P1 | RTX 5090, bfloat16 | 9 min | `5bd972f` | `results/h2/` |
| H3 | Rescue on five pairs | RTX 5090, bfloat16 | 199 min | `554b2f6` (P4: `fc01114`) | `results/h3/` |
| H5 | No-patch control, competitors, dark memories | RTX 5090, bfloat16 | 22 min | `6c800e3` | `results/h5/` |
| H6 | 14B recipient: probes and pairs P5 and P6 | L40S, bfloat16 | 72 min | `6b3e1b7` | `results/h6/` |

- **Versions:** torch 2.11.0+cu128, transformers 5.24.1. Model revisions are pinned in
  `configs/pairs.yaml`.
- **Tables and figures in this report:** `PYTHONPATH=src python analysis/report_tables.py` regenerates
  them in `results/report/` from the files in `results/`, with no GPU.
- **Runs:** the commands for each milestone are in the [`README.md`](README.md).
