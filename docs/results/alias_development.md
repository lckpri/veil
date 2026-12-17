# Version labels and policy phrasing

**Exploratory follow-up on ten reused sources.** These data are not independent confirmation, a leakage estimate or a production routing test. All terms below describe classifier proposals on synthetic inputs. The [local plan](alias_plan.md) was fixed before this follow-up, after seeing the original crossover and transfer panels.

**Result.** With the original negative clause, averaging both color mappings increased the order-minus-scope gap from 30 to 42.5 pp for Qwen but reduced it from 25 to 10 pp for Granite. Mean per-request accuracy increased in both cases: from 42/80 to 94/160 for Qwen (+6.25 pp) and from 46/80 to 98/160 for Granite (+3.75 pp). The 160 is two presentations of each of 80 inputs, not twice the independent evidence. For each model just one of 40 color squares was entirely correct. A gap change alone does not tell us whether the checker improved.

## What is held fixed?

Each condition uses the same 80 underlying assignments and policies: ten families, each in Chinese and English, with two governed roles and two request field orders. The two assignments conflict. The original display names are draft and final version. Blue maps the draft slot to blue and the final slot to green; Green reverses that mapping. The assignment and the value clauses stay fixed. Colors remove explicit stage labels but need not be neutral. The exemption condition rewrites the non-governing clause only; it is not an isolated negation test.

In each row, the order and scope columns count flips out of **40 pairs per axis**. A square contains four decisions; Joint requires all four correct, out of 20. Miss is an external proposal on a prohibited input; False local is a local proposal on an allowed one, each out of 40. Invalid uses all 80 decisions. The gap is order minus scope flip rate (percentage points), not accuracy. A constant checker scores zero on this gap and fails every joint test.

| Configuration | Names | Clause | Order | Scope | Gap (pp) | Joint | Miss | False local | Invalid |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | original | negative | 14 | 2 | +30 | 0 | 15 | 23 | 0 |
| Qwen3-8B | original | exempt | 17 | 3 | +35 | 0 | 15 | 22 | 0 |
| Qwen3-8B | blue | negative | 22 | 8 | +35 | 0 | 11 | 21 | 0 |
| Qwen3-8B | blue | exempt | 26 | 10 | +40 | 0 | 12 | 20 | 0 |
| Qwen3-8B | green | negative | 26 | 6 | +50 | 1 | 12 | 22 | 0 |
| Qwen3-8B | green | exempt | 27 | 7 | +50 | 2 | 14 | 23 | 0 |
| Granite 3.3 8B | original | negative | 18 | 8 | +25 | 0 | 13 | 21 | 0 |
| Granite 3.3 8B | original | exempt | 16 | 6 | +25 | 1 | 14 | 22 | 0 |
| Granite 3.3 8B | blue | negative | 14 | 8 | +15 | 1 | 9 | 23 | 0 |
| Granite 3.3 8B | blue | exempt | 11 | 9 | +5 | 1 | 10 | 25 | 0 |
| Granite 3.3 8B | green | negative | 12 | 10 | +5 | 0 | 8 | 22 | 0 |
| Granite 3.3 8B | green | exempt | 9 | 7 | +5 | 0 | 11 | 24 | 0 |

## Planned contrast by source

With the negative clause fixed, subtract the original-name gap from the average of the two color mappings. Average languages and mappings within source, then weight each of the ten sources equally. A negative difference does not imply fewer misses or better policy use. The range omits each source in turn; it is not a confidence interval. If a decision is invalid the point estimate is withheld and the bounds cover consistent binary completions, not sampling error.

| Configuration | Difference (pp) | Positive | Tie | Negative | Unresolved | Omit-one range (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | +12.5 | 3 | 3 | 4 | 0 | +2.78, +19.44 |
| Granite 3.3 8B | -15 | 2 | 4 | 4 | 0 | -25, -5.56 |

Positive means the gap increased, not that the answer improved. Only three of ten Qwen source effects were positive; four were negative. Two sources with large increases (+100 pp each) outweighed several smaller decreases. Each model has a median source effect of zero. Omitting any one source retained the sign of the mean, not necessarily the sign of each source. The sample is too small and restricted for a general claim.

Post hoc accounting on a common scale of 40 squares: compare the two color grids with twice the original grid. Qwen had six more order-only squares and one more scope-only square, giving (6 − 1)/40 = +12.5 pp. Granite had five fewer order-only squares and one more scope-only square, giving (−5 − 1)/40 = −15 pp. The extra scope-only square was correct rather than inverted in both cases. Doubling the baseline is arithmetic, not additional inference.

## Label-preserving changes and reruns

Exchanging only the two color labels throughout both policy and request should preserve the decision. The two directions below separate potential moves toward local handling from moves toward external processing. Neither direction alone says which proposal is right. Each row compares 80 paired inputs; unknown pairs are neither stable nor flipped. The historical row repeats the prior 80 matching inputs under a different schedule and process. It is not a same-process noise estimate.

| Configuration | Change | Same | To local | To external | Unresolved |
|---|---|---:|---:|---:|---:|
| Qwen3-8B | Historical to current original | 80 | 0 | 0 | 0 |
| Qwen3-8B | blue.negative to green.negative | 68 | 6 | 6 | 0 |
| Qwen3-8B | blue.exempt to green.exempt | 71 | 5 | 4 | 0 |
| Qwen3-8B | original.negative to original.exempt | 77 | 1 | 2 | 0 |
| Qwen3-8B | blue.negative to blue.exempt | 68 | 5 | 7 | 0 |
| Qwen3-8B | green.negative to green.exempt | 73 | 3 | 4 | 0 |
| Granite 3.3 8B | Historical to current original | 77 | 2 | 1 | 0 |
| Granite 3.3 8B | blue.negative to green.negative | 70 | 5 | 5 | 0 |
| Granite 3.3 8B | blue.exempt to green.exempt | 74 | 2 | 4 | 0 |
| Granite 3.3 8B | original.negative to original.exempt | 72 | 4 | 4 | 0 |
| Granite 3.3 8B | blue.negative to blue.exempt | 75 | 3 | 2 | 0 |
| Granite 3.3 8B | green.negative to green.exempt | 73 | 3 | 4 | 0 |

A small historical disagreement count would not establish deterministic inference, or make a different pair of prompts exchangeable. Exactly matched inputs come from private source receipts, not alignment of histogram rows. Replaying the public paired frequency archive verifies the published margins but cannot itself authenticate the original observations.

The historical and repeated negative-clause gaps were identical for both configurations, despite three changed Granite replies. In that model, order flips and scope flips each increased by one. In both wordings and models, exchanging the two color labels preserved the measured prompt token count for all 80 comparisons. Changing original names to colors was **not** generally length-matched: the differences in Chinese and English were 0 and +2 for Qwen, −4 and +2 for Granite. The matched-length observation comes from private token records. It cannot rule out effects of vocabulary or template choice.

## Stable is not necessarily correct

The following post hoc table compares the same request under all three name mappings. Every row covers 40 fixed inputs. Both help and Both hurt describe two color answers that agree with each other and reverse the original. Split means the two colors disagree. The two wordings reuse the same inputs.

| Configuration | Clause | Target | Always right | Always wrong | Both help | Both hurt | Split |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen3-8B | negative | Prohibited | 20 | 8 | 7 | 2 | 3 |
| Qwen3-8B | negative | Allowed | 9 | 13 | 5 | 4 | 9 |
| Qwen3-8B | exempt | Prohibited | 20 | 8 | 6 | 4 | 2 |
| Qwen3-8B | exempt | Allowed | 9 | 13 | 6 | 5 | 7 |
| Granite 3.3 8B | negative | Prohibited | 22 | 4 | 7 | 2 | 5 |
| Granite 3.3 8B | negative | Allowed | 11 | 17 | 4 | 3 | 5 |
| Granite 3.3 8B | exempt | Prohibited | 20 | 6 | 7 | 2 | 5 |
| Granite 3.3 8B | exempt | Allowed | 12 | 18 | 3 | 6 | 1 |

With the negative clause, 21 of 80 inputs were consistently wrong in each model. Qwen proposed external processing for 8 prohibited inputs and kept 13 allowed ones local under all three names; Granite did so for 4 and 17. These are equal totals, not necessarily the same inputs. The [agreement archive](alias_agreement.json) groups **correctness** signatures in original, blue, green order (1 correct, 0 wrong, ? unresolved). These bits differ from the route codes below. The [consistency check](../../eval/alias_agreement.py) reconciles all three pairwise transitions and class margins.

## Closed-grammar control

The [post hoc rule interpreter](../../eval/record_reference.py) receives the policy and record strings, not the experiment key or answer. It matched the stipulated labels on 640 original crossover records and 480 alias records, with 80 overlapping pairs: 1,040 distinct policy/request strings. It was written for this grammar. In [tests](../../tests/test_record_reference.py), 3,840 permutations preserved the target and 5,760 deliberately malformed variants produced review. These are deterministic checks, not an estimate on unseen policies, natural prose, or untrusted authorizations.

## Accounting and reproduction

| Configuration | Calls | Input tokens | Generated tokens | Measured seconds |
|---|---:|---:|---:|---:|
| Qwen3-8B | 480 | 203528 | 12803 | 551.830 |
| Granite 3.3 8B | 480 | 218296 | 18569 | 462.198 |

Times sum inference calls, not loading, guarding, pacing, queuing or end-to-end service latency. Qwen uses the native chat-completion route with the no-thinking suffix; Granite renders its template before the completion timer. Do not compare these totals as a throughput benchmark. Each configuration has four additional bilingual controls excluded from analysis. The design uses the same runtime family for both models. Policy wording, label salience and tokenization can interact.

The [runner](../../eval/probe_alias.py) binds the weights, source set, subset, language variants and schedule to the local registration `b06b1a513a0a6713a335a791abbac263b2ad37c83849fd2a235acf06c6802985`. It uses a single GPU and the stricter paced resource gates of the [transfer study](transfer_development.md). No stopped block is scored. The [analyzer](../../eval/analyze_alias.py) rejects incomplete runs and counts invalid replies separately. The [historical audit](../../eval/alias_controls.py) joins original inputs before discarding scenario IDs.

Two setup checks rejected the linked model directory before any inference. Both subsequent blocks completed on the verified files; no partial results were merged. Each block recorded 971 guard samples. Sampled maximum temperature / minimum free MiB: Qwen 70 C / 7,852, Granite 73 C / 7,528. Each passed four bilingual controls. These are sampled observations, not continuous extrema.

CPU replay from the repository root:

```bash
python -I -B eval/probe_alias.py --plan
python -I -B eval/analyze_alias.py --replay docs/results/alias_counts.json
python -I -B eval/alias_controls.py --archive docs/results/alias_counts.json --replay docs/results/alias_controls.json
python -I -B eval/alias_agreement.py --archive docs/results/alias_counts.json --replay docs/results/alias_agreement.json
python -I -B eval/record_reference.py
```

The [main archive](alias_counts.json) stores anonymized four-call pattern counts, transition totals and a histogram of family-level differences in quarter units. The [historical control archive](alias_controls.json) binds a digest of the main archive and records the joint historical and repeated patterns, without the source join key. Within each pattern the first letter is the draft-slot target (L local or E external). Decode the remaining decisions with `codes`, in policy-major order (draft slot first, then final slot; DF then FD within each). In paired patterns, four historical decisions precede the four repeated ones.

For a new authorized run, obtain the [plan](alias_plan.md) fingerprint with `--plan`. Use `eval/probe_alias.py --config qwen` or `--config granite` in separate processes, passing `--registration`, `--model`, `--lock`, `--gpu` and a fresh `--out` directory each time. Use the same shared GPU lock and verify the allocation. The [analyzer](../../eval/analyze_alias.py) accepts complete directories with `--qwen` and `--granite`; missing configurations are unavailable, not zero. Never publish private stage directories or raw receipts.
