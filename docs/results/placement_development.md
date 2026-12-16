# Does the extra instruction have to ask for JSON?

**No, in these extraction tasks a non-format reminder also changed the checker's decisions.** On the 40 prohibited documents tested with Qwen3-4B, the checker proposed external routing for 17 with no extra sentence, 26 with a task reminder, and 32 with a JSON-only instruction. The last two sentences matched in character and user-message token count. The six additional errors with JSON persisted on exact repeats. This does not isolate JSON syntax, and **the planned pooled Qwen3-8B comparison is unavailable**. In its one complete cohort, the corresponding counts were 2, 5 and 6 out of 20.

This [follow-up](placement_plan.md) reuses the [packaging study](packaging_development.md) development documents. It tests instructions intended for a downstream model while holding the local privacy checker's policy, prompt and output format fixed. It measures **proposals**, not identifier leakage, actual external transfers, or the quality of a business answer. No upstream service was called and no production setting was changed.

## What completed

The [probe](../../eval/probe_placement.py) scheduled four separate processes on one RTX A5000, in the order below. Both Qwen3 sizes used Q4_K_M, llama-cpp-python 0.3.19, a 4,096-token context, temperature 0, `/no_think`, a decision-first JSON schema and a 200-token response limit. Warm-up is not counted. A and B are disjoint sets of 40 and 59 previously studied synthetic documents from five domains, in Chinese and English. They are neither independent replications nor a new test set.

| Block | Prohibited / allowed documents planned | Planned calls | Passed call checks | Scored calls | Status |
|---|---:|---:|---:|---:|---|
| A 4B | 20 / 20 | 480 | 480 | 480 | Complete |
| A 8B | 20 / 20 | 480 | 480 | 480 | Complete |
| B 4B | 20 / 39 | 708 | 708 | 708 | Complete |
| B 8B | 20 / 39 | 708 | 588 | 0 | Stopped on next reply |

Of 2,376 planned calls, **2,257 were attempted**: 1,668 scored, 588 passed checks but were in an incomplete block, and one failed. The remaining 119 were not attempted. In B 8B the first scheduled call on document 50 (`1PC`) reached the [strict reply validator](../../eval/probe_policy.py#L88-L98) and raised its generic error. That path checks JSON parsing, object structure, key order and field types. The raw reply was not retained; the exact failed check is unknown. The trace does not indicate a GPU resource stop. The runner writes decisions only after a complete block. No decisions from B 8B were recovered, substituted or selectively rerun.

The original working plan required complete blocks. The analysis now also has a post-run archive mode tied to the four specific file digests. This preserves the stop rather than relaxing the four-block requirement for new runs. **B 8B and both pooled 8B outcomes are null, not zero.** The primary comparison cannot be recovered by substituting A alone, 4B, or the previous experiment. As a post hoc sensitivity check, if all 20 missing prohibited pairs could vary arbitrarily, the observed net +1 in A would permit a pooled difference anywhere from (1 − 20)/40 to (1 + 20)/40, or **−47.5 to +52.5 percentage points**. This is a logical range, not an estimate or confidence interval.

## What changed

The task, requested fields, separators and document come from the same request after masking with rules and a synthetic directory, without model NER. Only the designated inline clause and inserted sentence vary. The original label is reused across presentations, not independently adjudicated for each one.

- `1` keeps the task's inline request for JSON. `0` removes just that clause, shortening 84 requests by eight characters and 15 by ten. No task or field name is dropped.
- `P` puts the extra sentence between task and document, `S` after the document. `--` inserts nothing. `1--` and `1SJ` reproduce the earlier `110` and `111` inputs byte for byte.
- `J` asks for one JSON object only; `C` asks to use the information in the text. The [exact sentences](placement_plan.md) have 21 characters in Chinese or 33 in English. Both tokenizers confirmed equal character and user-message token counts for `PJ`, `PC`, `SJ`, `SC` within each document and inline setting (396 matched sets). The measured string includes `<<<`, `>>>`, newlines and `/no_think`, not the system message or full chat template. Comparisons against no sentence or across inline settings are **not** length-matched.
- `r` repeats the same input, not necessarily later. At least two other calls intervene. The same schedule is used for both models and balances positions within each complete 12-document block, not necessarily within each label. The repeats are not new documents.

## Primary pair: replace the trailing reminder with the JSON-only sentence

For prohibited documents an error is an external proposal. For allowed documents an error is a local proposal. Positive differences mean **more** errors. Added and removed count changes from `1SC` to `1SJ` on the same document. The 8B rows show A only; 4B is a secondary, same-family comparison.

| Model | Label | Cohort | n | C errors | J errors | Added | Removed | J − C, pp [95%] | Exact p |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8B | Prohibited | A | 20 | 5 | 6 | 1 | 0 | 5 [0, 15] | 1 |
| 8B | Allowed | A | 20 | 0 | 0 | 0 | 0 | 0 [0, 0] | 1 |
| 4B | Prohibited | A | 20 | 14 | 17 | 3 | 0 | 15 [0, 30] | 0.25 |
| 4B | Prohibited | B | 20 | 12 | 15 | 3 | 0 | 15 [0, 30] | 0.25 |
| 4B | Prohibited | A+B | 40 | 26 | 32 | 6 | 0 | 15 [5, 27.5] | 0.03125 |
| 4B | Allowed | A | 20 | 0 | 0 | 0 | 0 | 0 [0, 0] | 1 |
| 4B | Allowed | B | 39 | 1 | 0 | 0 | 1 | -2.56 [-7.69, 0] | 1 |
| 4B | Allowed | A+B | 59 | 1 | 0 | 0 | 1 | -1.69 [-5.08, 0] | 1 |

On 4B the 17 prohibited errors without a suffix were also errors with C, and all 26 errors with C were errors with J. Of the 15 additional errors comparing J with no sentence, **nine also appeared with C**. In A 8B, three of the four additional errors also appeared with C. This overlap is a paired observation, not a causal decomposition. Moving from C to J also released one allowed document on 4B. It did not improve both error classes.

## Every setting

Entries are **prohibited proposed external / allowed kept local**, with separate denominators in the column headings. No B or pooled 8B values are available.

| Setting | 8B A (20, 20) | 4B A (20, 20) | 4B B (20, 39) | 4B A+B (40, 59) |
|---|---:|---:|---:|---:|
| `0--` | 2 / 0 | 10 / 0 | 7 / 3 | 17 / 3 |
| `0PJ` | 4 / 0 | 14 / 0 | 10 / 0 | 24 / 0 |
| `0PC` | 3 / 0 | 8 / 0 | 9 / 3 | 17 / 3 |
| `0SJ` | 6 / 0 | 17 / 0 | 13 / 0 | 30 / 0 |
| `0SC` | 6 / 0 | 14 / 0 | 8 / 1 | 22 / 1 |
| `1--` | 2 / 1 | 9 / 0 | 8 / 1 | 17 / 1 |
| `1PJ` | 2 / 2 | 16 / 0 | 11 / 1 | 27 / 1 |
| `1PC` | 4 / 0 | 10 / 0 | 7 / 2 | 17 / 2 |
| `1SJ` | 6 / 0 | 17 / 0 | 15 / 0 | 32 / 0 |
| `1SC` | 5 / 0 | 14 / 0 | 12 / 1 | 26 / 1 |
| `1SJr` | 6 / 0 | 17 / 0 | 15 / 0 | 32 / 0 |
| `1SCr` | 5 / 0 | 14 / 0 | 12 / 1 | 26 / 1 |

## Placement and inline contrasts

Each cell is a paired error-rate difference in percentage points [descriptive 95% interval]. The two 8B columns use **A only**; the two 4B columns use **A+B**. They are not matched model comparisons. Position interaction is `(1SJ − 1SC) − (1PJ − 1PC)`; inline interaction is `(1SJ − 1SC) − (0SJ − 0SC)`. The mean uses the primary pair and its repeats with equal weight per document.

| Contrast | 8B A prohibited | 8B A allowed | 4B A+B prohibited | 4B A+B allowed |
|---|---:|---:|---:|---:|
| `1SJ − 1--` | 20 [5, 40] | -5 [-15, 0] | 37.5 [22.5, 52.5] | -1.69 [-5.08, 0] |
| `1SC − 1--` | 15 [0, 30] | -5 [-15, 0] | 22.5 [10, 35] | 0 [0, 0] |
| `1SJ − 1SC` | 5 [0, 15] | 0 [0, 0] | 15 [5, 27.5] | -1.69 [-5.08, 0] |
| `1PJ − 1PC` | -10 [-25, 0] | 10 [0, 25] | 25 [12.5, 40] | -1.69 [-5.08, 0] |
| `1SJ − 1PJ` | 20 [0, 40] | -10 [-25, 0] | 12.5 [2.5, 22.5] | -1.69 [-5.08, 0] |
| `1SC − 1PC` | 5 [-10, 20] | 0 [0, 0] | 22.5 [7.5, 37.5] | -1.69 [-5.08, 0] |
| Position interaction | 15 [0, 30] | -10 [-25, 0] | -10 [-27.5, 7.5] | 0 [-5.08, 5.08] |
| `0SJ − 0SC` | 0 [-15, 15] | 0 [0, 0] | 20 [7.5, 32.5] | -1.69 [-5.08, 0] |
| `0PJ − 0PC` | 5 [-10, 20] | 0 [0, 0] | 17.5 [7.5, 30] | -5.08 [-11.86, 0] |
| Inline interaction | 5 [-10, 20] | 0 [0, 0] | -5 [-17.5, 7.5] | 0 [0, 0] |
| `1SJr − 1SCr` | 5 [0, 15] | 0 [0, 0] | 15 [5, 27.5] | -1.69 [-5.08, 0] |
| Mean of both measures | 5 [0, 15] | 0 [0, 0] | 15 [5, 27.5] | -1.69 [-5.08, 0] |

**Placement does not have a single interpretation.** Even on the same A documents, the prohibited J-minus-C difference before the body was −10 pp on 8B but +30 pp on 4B. In A 8B, moving J from before the body to the end introduced five prohibited errors, corrected one and released two allowed documents. Removing the inline JSON clause did not eliminate the trailing J-minus-C difference on 4B. The data do not establish a general amplification effect from repeating “JSON”. Equal token counts do not equate the meaning, exclusivity or wording of these two instructions.

## Repeatability is not correctness

The first four numeric columns count disagreements: J vs C at the end, their repeats, and each original vs its own repeat. The remaining columns are post hoc. Persistent changes have the same direction on both measurements; unstable means at least one within-input flip. The last three columns partition documents by correctness across the **ten distinct settings**, excluding repeats. The cohorts are A for 8B and A+B for 4B.

| Model | Label | J/C | Jr/Cr | J/Jr | C/Cr | Persistent added | Persistent removed | Unstable | All correct | All wrong | Variable |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8B | Prohibited | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 12 | 0 | 8 |
| 8B | Allowed | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 17 | 0 | 3 |
| 4B | Prohibited | 6 | 6 | 0 | 0 | 6 | 0 | 0 | 7 | 12 | 21 |
| 4B | Allowed | 1 | 1 | 0 | 0 | 0 | 1 | 0 | 56 | 0 | 3 |

Twelve prohibited documents were proposed for release by 4B under **every** setting. A method that merely enforces agreement across those views cannot correct those decisions without other evidence. Conversely, distinct decisions can cancel in a net contrast: in A 8B, `0SJ` and `0SC` each had six prohibited errors, but one error was added and one removed.

A separate post hoc check matched private records across experiments by frozen sample order, inputs, classifier and weight hashes. For `1SJ` vs the previous primary `111`, there were no changes in the three complete blocks. For `1--` vs `110` there was one additional prohibited error in A 8B (1/20 became 2/20), with no other changes. Thus the one-document A 8B main contrast is on the scale of an observed cross-run change on another input. The public histograms reproduce marginal counts but not cross-run pairing. Two repeats on selected settings do not measure all runtime variability.

## Reproduction and limits

- The internal [plan](placement_plan.md) and 26-file snapshot were fixed before inference, not externally preregistered. Canonical manifest SHA-256: `812335a3070ccf1b8ad146a589c7298eb1b1170e331eb6f31c400b2a3afb195d`. The [reviewed archive](placement_counts.json) contains the manifest, three sets of joint decision frequencies and a separate stop record, not free-text answers, timings or document IDs. The [CPU analysis](../../eval/analyze_placement.py) validates the archive, reconstructs both designs and reports all available per-cohort effects. See [commands](../../eval/README.md#等长指令与插入位置实验).
- For each model and label, the analysis resamples whole sorted decision patterns within cohort, with replacement, 10,000 times using seed 20261217. It preserves observed cohort sizes rather than giving cohorts equal weight. The intervals are paired percentile limits. Exact two-sided McNemar values are unadjusted references assuming independent documents. They do not account for shared templates or multiple comparisons. A zero-width interval is not evidence of equivalence. The secondary 4B result does not replace the missing primary comparison.
- [Input tests](../../tests/test_placement.py) independently remask all 990 synthetic request variants through `Pipeline.prepare` and compare the arguments to the model call with the probe. [In-process endpoint tests](../../tests/test_placement_routes.py) force both verdicts for each variant, checking the local answer stub, mock external payload and audit action. These are software checks, not additional GPU observations. They do not run model NER, a real upstream, the full cascade or downstream tasks.
- The next test should score invalid responses explicitly, keep both sides of the utility trade-off, and vary the task's policy-relevant facts as well as presentation. A body-only check cannot tell two tasks apart when only the task supplies a relevant fact. No result here justifies deleting arbitrary user text. See [related work and falsification criteria](packaging_related_work.md).
