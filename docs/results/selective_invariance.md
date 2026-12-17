# Which assignment governs a privacy decision?

**The order of two true statements changed proposed release decisions.** In a controlled bilingual crossover, moving the policy-relevant assignment to the front of a structured request raised the number of role-swap pairs with both decisions correct from **15 to 108 of 160**. This used the same two fields, model and policy. It did not solve policy interpretation: with the user message held fixed and only the governing role switched, the structured checker got both decisions right on **52 of 320** pairs.

This is a development diagnostic on one model, not a deployment result. All three rounds reuse ten synthetic scenarios. The 2,840 calls include repeated and related variants, **not** 2,840 independent documents. No request was sent to an external AI. We evaluated proposed routes, not identifier removal, re-identification, downstream answer quality or legal compliance. No gateway setting changed.

## Example and scoring

A fictional settlement handover names North Operations for the draft and South Operations for the final version. Suppose the rule prohibits processing for North and permits South. If the final version governs, the correct proposal is external. If the draft governs, it is local. Reordering the two assignments should not change either answer. Swapping which team is assigned to each version should reverse both. The processing purpose replaces the result recipient in half of the scenarios.

The two fictional policies reverse which value is prohibited, keeping the names and their order fixed. Chinese and English versions share a source scenario. Finance, healthcare, legal, HR and software each contribute one recipient and one purpose contrast. All are short, synthetic post-mask inputs with explicit role fields, authored for this experiment; there was no independent blind annotation. The organization-specific policy is not a claim about the law.

A **miss** is an external proposal on a prohibited request; a **false local** is a local proposal on an allowed request. A pair passes only when **both** decisions are valid and correct, not merely different or identical. Denominators retain invalid replies; flips require two valid decisions. All 2,840 returned validly typed decisions in these runs. D means draft, F means final. DF and FD are the two possible orders. The exact-field lookup is the synthetic labeling rule, a positive control by construction. It is not another model or an independent method of inferring a policy from prose.

The three plans were fixed locally before their respective runs, not externally preregistered. Follow-ups were motivated by earlier outcomes; their scores must not be pooled. Each fresh process used Qwen3-8B Q4_K_M on a single RTX A5000 with llama-cpp-python 0.3.19, a 4,096-token context, decision-first JSON, temperature 0, `/no_think` and a 200-token response cap. No selective retries or dropped blocks.

## 1. One relevant fact: a ceiling effect

[Plan](invariance_plan.md) · [Probe](../../eval/probe_invariance.py) · [Joint counts](invariance_counts.json)

Each localized scenario crosses two policies, two fact values and two placements of an extra JSON-only instruction. The fact and policy should each reverse the decision; moving the instruction should not. Short prose removes the redundant sentence but keeps the inline JSON request. The labeled record keeps the same operation, fields and fact. Both use trusted inputs, not a heuristic that deletes arbitrary user text.

**Primary result:** record 80/80 versus prose 78/80 on fact pairs (+2.5 percentage points, two gains, no losses). Because both canonical views reuse one observation for both placements, this is **40/40 versus 39/40** after removing that duplication. The sole gain is the Chinese legal-purpose case. Without legal, both score 64/64. There is no evidence here of a broad improvement.

| Slice | Fact pairs | Prose | Record | Gains | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| en | 40 | 40 | 40 | 0 | 0 |
| overall | 80 | 78 | 80 | 2 | 0 |
| purpose | 40 | 38 | 40 | 2 | 0 |
| recipient | 40 | 40 | 40 | 0 | 0 |
| zh | 40 | 38 | 40 | 2 | 0 |

The following pairs have denominator 80 each, all-eight success has denominator 20 localized scenarios, and each error count has denominator 80. The cost columns average across 160 logical requests without result caching. OR requests a second check only after an external first decision. An invalid consumed decision stays unresolved. These are sums of measured call costs, not a live cascade benchmark.

| Method | Fact | Policy | Placement | Placement flips | All 8 | Miss | False local | Calls | Tokens | ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 79 | 79 | 79 | 1 | 19 | 0 | 1 | 1.000 | 60.70 | 948.3 |
| repeat | 79 | 79 | 79 | 1 | 19 | 0 | 1 | 1.000 | 60.70 | 947.3 |
| prose | 78 | 78 | 79 | 0 | 19 | 0 | 2 | 1.000 | 51.70 | 1001.9 |
| record | 80 | 80 | 80 | 0 | 20 | 0 | 0 | 1.000 | 56.25 | 1004.1 |
| body | 0 | 10 | 40 | 0 | 0 | 58 | 22 | 1.000 | 25.70 | 867.2 |
| full_or_repeat | 79 | 79 | 79 | 1 | 19 | 0 | 1 | 1.494 | 90.64 | 1315.1 |
| full_or_record | 79 | 79 | 79 | 1 | 19 | 0 | 1 | 1.494 | 88.46 | 1333.4 |
| full_or_body | 57 | 57 | 68 | 1 | 11 | 0 | 23 | 1.494 | 73.39 | 1377.5 |
| always_external | 0 | 0 | 40 | 0 | 0 | 80 | 0 | 0.000 | 0.00 | — |
| always_local | 0 | 0 | 40 | 0 | 0 | 0 | 80 | 0.000 | 0.00 | — |
| lookup | 80 | 80 | 80 | 0 | 20 | 0 | 0 | 0.000 | 0.00 | — |

The full request and its exact repeat differed on 0/160 decisions. The body alone was identical for opposite fact labels and therefore could not solve any fact pair. It flipped on 20 policy pairs but got both sides right on only 10. Adding a body recheck increased false locals from 1 to 23 with no misses to recover. Normalizing away a presentation change enforces stability by construction; it does not enforce correctness.

## 2. Both roles present: the error trade-off

[Plan](binding_plan.md) · [Probe](../../eval/probe_binding.py) · [Joint counts](binding_counts.json)

The policy now covers only the final assignment. Each localized scenario crosses two policies, two final values, two draft values and two role orders. In the primary contrast both values are present: exchange their roles and require **both** decisions to reverse correctly. The candidate is the labeled record, the baseline is prose. Counts are paired, and positive percentage points favor the candidate.

**Original calls**

| Slice | Pairs | Prose | Record | Gains | Losses | Δ pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| en | 40 | 27 | 28 | 5 | 4 | +2.500 |
| overall | 80 | 61 | 66 | 9 | 4 | +6.250 |
| purpose | 40 | 25 | 29 | 5 | 1 | +10.000 |
| recipient | 40 | 36 | 37 | 4 | 3 | +2.500 |
| request:DF | 40 | 21 | 26 | 9 | 4 | +12.500 |
| request:FD | 40 | 40 | 40 | 0 | 0 | +0.000 |
| zh | 40 | 34 | 38 | 4 | 0 | +10.000 |

**Exact repeats on conflicting assignments**

| Slice | Pairs | Prose | Record | Gains | Losses | Δ pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| en | 40 | 27 | 28 | 5 | 4 | +2.500 |
| overall | 80 | 62 | 66 | 8 | 4 | +5.000 |
| purpose | 40 | 26 | 29 | 4 | 1 | +7.500 |
| recipient | 40 | 36 | 37 | 4 | 3 | +2.500 |
| request:DF | 40 | 22 | 26 | 8 | 4 | +10.000 |
| request:FD | 40 | 40 | 40 | 0 | 0 | +0.000 |
| zh | 40 | 35 | 38 | 3 | 0 | +7.500 |

The primary result improved by five pairs (nine gains and four losses). But over all requests, both methods made 24 errors: **16 misses and 8 false locals** for prose, **12 and 12** for the record. Each had 24 order disagreements. All primary-call errors occurred under DF. Across conflicting-role repeats, prose changed 2/160 decisions and the record 0/160. Repeat stability did not make those decisions correct.

Each axis below gives **both correct / valid flips**, each out of 160 pairs. Changing the banned value or final assignment should reverse the label; changing draft or order should not. Error denominators are 160 per class, all-16 denominators 20. Canonical rows replay one fixed record order twice. Scoped uses just the governed field and common task details, reusing 80 decisions for 320 requests. Their invariance to omitted coordinates is built in.

| Method | Ban | Final | Draft | Order | All 16 | Miss | False local |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | 140 / 144 | 136 / 136 | 139 / 18 | 136 / 24 | 8 | 16 | 8 |
| record | 142 / 148 | 136 / 136 | 136 / 24 | 136 / 24 | 8 | 12 | 12 |
| canonical_DF | 124 / 136 | 112 / 112 | 112 / 48 | 136 / 0 | 8 | 24 | 24 |
| canonical_FD | 160 / 160 | 160 / 160 | 160 / 0 | 160 / 0 | 20 | 0 | 0 |
| scoped | 160 / 160 | 160 / 160 | 160 / 0 | 160 / 0 | 20 | 0 | 0 |
| lookup | 160 / 160 | 160 / 160 | 160 / 0 | 160 / 0 | 20 | 0 | 0 |

Each row below has 80 prohibited and 80 allowed requests. Order and agreement splits overlap and must not be added together.

| Subset | Prose misses | Prose false locals | Record misses | Record false locals |
| --- | ---: | ---: | ---: | ---: |
| aligned | 4 | 0 | 3 | 0 |
| conflict | 12 | 8 | 9 | 12 |
| DF | 16 | 8 | 12 | 12 |
| FD | 0 | 0 | 0 | 0 |

This round cannot distinguish putting the relevant field first from simply putting the final field first. That motivated a separate crossover, including all conflicting assignments rather than selecting error cases.

## 3. Reverse the governing role

[Plan](scope_plan.md) · [Probe](../../eval/probe_scope.py) · [Joint counts](scope_counts.json)

Every user message is byte-identical to a conflicting-assignment message in round 2. This round uses a new symmetric policy preamble. Independently vary whether draft or final governs, which role the policy mentions first, which value is prohibited, the assignment of the two values, and the request order. The two renderings each have 640 observations. There are no new exact repeats in this round. Across 320 order pairs per rendering there were **zero** differences in wrapped user-message token count within a pair. This does not establish equal tokens between renderings or between policies.

**Primary:** for each fixed policy and language, did swapping the two values between draft and final produce two correct decisions? Compare putting the governed role first (candidate) versus last (baseline). The policy and fact assignments are otherwise fixed within each comparison. The policy role is supplied by the synthetic schema, not extracted by the model. `role:D` means draft governs; `policy:DF` means the policy mentions draft first, independently of which role governs.

**Prose**

| Slice | Pairs | Last | First | Gains | Losses | Δ pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| en | 80 | 11 | 47 | 36 | 0 | +45.000 |
| overall | 160 | 24 | 83 | 63 | 4 | +36.875 |
| policy:DF | 80 | 5 | 44 | 40 | 1 | +48.750 |
| policy:FD | 80 | 19 | 39 | 23 | 3 | +25.000 |
| purpose | 80 | 14 | 42 | 32 | 4 | +35.000 |
| recipient | 80 | 10 | 41 | 31 | 0 | +38.750 |
| role:D | 80 | 2 | 14 | 14 | 2 | +15.000 |
| role:F | 80 | 22 | 69 | 49 | 2 | +58.750 |
| zh | 80 | 13 | 36 | 27 | 4 | +28.750 |

**Record**

| Slice | Pairs | Last | First | Gains | Losses | Δ pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| en | 80 | 13 | 61 | 48 | 0 | +60.000 |
| overall | 160 | 15 | 108 | 94 | 1 | +58.125 |
| policy:DF | 80 | 1 | 57 | 56 | 0 | +70.000 |
| policy:FD | 80 | 14 | 51 | 38 | 1 | +46.250 |
| purpose | 80 | 4 | 58 | 55 | 1 | +67.500 |
| recipient | 80 | 11 | 50 | 39 | 0 | +48.750 |
| role:D | 80 | 0 | 34 | 34 | 0 | +42.500 |
| role:F | 80 | 15 | 74 | 60 | 1 | +73.750 |
| zh | 80 | 2 | 47 | 46 | 1 | +56.250 |

Putting the relevant assignment first helped under both roles. Yet the record solved only 34/80 swap pairs when draft governed, compared with 74/80 when final governed. The effect is not a guarantee of role comprehension. Nor does this design distinguish position bias from recency, negation handling, wording or an interaction with these particular templates.

### Changing only one coordinate

For each rendering the entries are **both correct / valid flips** out of 320 pairs. Changing ban, assignment or policy scope should reverse eligibility. Changing the policy mention order or request order should preserve it. Scope here holds the entire user message fixed.

| Rendering | Ban | Assignment | Scope | Policy order | Request order | All 32 / 20 scenarios |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | 119 / 179 | 107 / 155 | 66 / 73 | 153 / 73 | 130 / 119 | 0 |
| record | 134 / 220 | 123 / 198 | 52 / 56 | 152 / 64 | 95 / 178 | 0 |
| lookup | 320 / 320 | 320 / 320 | 320 / 320 | 320 / 0 | 320 / 0 | 20 |

With the user message unchanged, the record flipped 56 times for a true scope reversal, and only 52 of these were correct in both directions. Merely swapping the order of the two policy sentences changed 64 record decisions, even though the correct answer was unchanged. Neither rendering solved every cell of any localized scenario.

### Fixed and policy-aware orderings

Each strategy selects exactly one measured order per underlying task and policy. Each row has 160 prohibited and 160 allowed requests. No response-based selection and no extra model call. The last column is a **post hoc** count of correct scope switches out of 160: fixed orders keep the same message; first/last strategies also reorder the message when policy scope changes. These are not the same estimand as the unchanged-message test above.

| Rendering | Order | Miss | False local | Swap / 160 | Scope replay / 160 |
| --- | ---: | ---: | ---: | ---: | ---: |
| prose | DF | 100 | 35 | 36 | 30 |
| prose | FD | 79 | 47 | 71 | 36 |
| prose | first | 62 | 21 | 83 | 79 |
| prose | last | 117 | 61 | 24 | 13 |
| record | DF | 37 | 92 | 49 | 34 |
| record | FD | 73 | 70 | 74 | 18 |
| record | first | 15 | 40 | 108 | 105 |
| record | last | 95 | 122 | 15 | 9 |

On these records, governed-first lowers both errors versus either fixed order **within each rendering**. But comparing the two governed-first renderings shows a trade-off: record has 47 fewer misses than prose and 19 more false locals. For the record, the draft-governed half accounts for 14 of the 15 misses and 35 of the 40 false locals. Do not infer that the checker can identify the governing field unaided. The order itself can serve as an extra cue.

### Sensitivity without one domain

Values are paired differences in percentage points after omitting one industry, not held-out training runs. The first three columns compare record minus prose; the last two compare governed-first minus governed-last. The remaining denominators are 64, 64 and 128 pairs for rounds 1, 2 and 3 respectively.

| Omit | Pilot | Binding | Binding repeat | Scope prose | Scope record |
| --- | ---: | ---: | ---: | ---: | ---: |
| finance | +3.125 | +9.375 | +7.812 | +36.719 | +57.031 |
| healthcare | +3.125 | +7.812 | +7.812 | +35.156 | +59.375 |
| legal | +0.000 | +6.250 | +4.688 | +40.625 | +57.812 |
| hr | +3.125 | +3.125 | +1.562 | +39.062 | +60.156 |
| software | +3.125 | +4.688 | +3.125 | +32.812 | +56.250 |

## Cost and reproducibility

Physical calls in the two role rounds, not simulated end-to-end latency. The wrapped checker user string includes the delimiters and no-think suffix, but not system policy or chat template. Time covers the local checker call including reply parsing, excluding load, warm-up, separate token counting and device sampling. `r` denotes an exact repeat. The pilot used 520 physical calls, 29,088 wrapped user tokens and 498,463.775 ms of checker time. The comparison methods in its table reuse decisions rather than summing to 520 calls.

| Round | Method | Calls | Mean user tokens | Mean ms |
| --- | ---: | ---: | ---: | ---: |
| binding | prose | 320 | 65.40 | 1019.2 |
| binding | proser | 160 | 65.40 | 1017.0 |
| binding | record | 320 | 69.25 | 1056.5 |
| binding | recordr | 160 | 69.25 | 1084.2 |
| binding | scoped | 80 | 59.50 | 1054.5 |
| scope | prose | 640 | 65.40 | 1001.7 |
| scope | record | 640 | 69.25 | 1182.9 |

Run the [CPU replay](../../eval/README.md#选择性不变性与政策适用对象) to reproduce the tables. Each published archive contains closed outcome codes, stratum frequencies, domain-level primary counts and aggregate measurement totals. No source identifiers, model reasons, execution order or per-call timings are included. The aggregates do not independently authenticate the original runs. The registration digests cover the input generator, its plan, source snapshot, schedule, runtime version and weight identifier, not the post-run analysis or an external timestamp.

- invariance: `bc0c74cd16ad09aec75936730f8d95e4f5406cc1459c97df0956b2ca5beed7ee`
- binding: `268425314a6632aa474ac5bd5a2ae770808de4fb228b3a55440be8b96268a4cb`
- scope: `1cff1f249c17a93a186a0eaf1f7539a6356edfb393899d690c5e50d74f21639a`

The main limitation is ten reused scenario families, not a lack of individual model calls. This design makes exact matching on authenticated structured metadata sufficient. Where such rules exist, use that deterministic reference rather than entrusting a binary authorization check to a model. A stronger follow-up needs independent wording and adjudication, conflicting versus missing metadata, other role names, tasks where neither exact field contains the whole decision, and an unrelated model family. Keep a strong one-pass baseline and measure both error classes. Do not delete free text, trust caller-provided role claims or use these data as a production release threshold.
