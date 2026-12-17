# When is governed-first ordering worth using?

**Development replay, not a deployment threshold.** A role selector can be right equally often and still induce very different errors. On the structured requests, picking the first versus the last role mentioned in the policy gets the governed role right on 80 of 160 policies either way. Yet the former yields 61 false external and 92 false local proposals; the latter yields 49 and 70. The identity of mistakes matters.

## Inputs and comparison

This is a post hoc sensitivity analysis of the [original scope crossover](selective_invariance.md), not new inference. The [archived counts](scope_counts.json) contain 1,280 valid Qwen3-8B decisions on ten reused bilingual synthetic sources. There are 160 distinct full policies and just eight distinct two-sentence applicability directives (language × governed role × mention order). These are **not** 160 independent source families. There is no network transmission or measurement of actual disclosure.

For a fixed policy and rendering, both opposite assignments appear in both request orders. One assignment prohibits and one permits external processing. A selector chooses which role to put first and must use that choice on both assignments and renderings. It never drops a field. Choosing the wrong role in this binary design is exactly governed-last. This analysis does not extend to missing, conflicting or jointly governed roles.

Each count column below has denominator 160, not the number of calls. The final column requires the two opposite assignments to be simultaneously correct. DF means draft first and FD means final first. Mention refers to order in the policy, not the request.

| Rendering | Rule | Wrong role | False external | False local | Both assignments correct |
|---|---|---:|---:|---:|---:|
| prose | DF | 80 | 100 | 35 | 36 |
| prose | FD | 80 | 79 | 47 | 71 |
| prose | First mention | 80 | 94 | 58 | 48 |
| prose | Last mention | 80 | 85 | 24 | 59 |
| prose | Known role first | 0 | 62 | 21 | 83 |
| prose | Known role last | 160 | 117 | 61 | 24 |
| record | DF | 80 | 37 | 92 | 49 |
| record | FD | 80 | 73 | 70 | 74 |
| record | First mention | 80 | 61 | 92 | 54 |
| record | Last mention | 80 | 49 | 70 | 69 |
| record | Known role first | 0 | 15 | 40 | 108 |
| record | Known role last | 160 | 95 | 122 | 15 |

The closed-schema control reads only the two isolated policy sentences, with an exact positive and negative phrase for the two distinct roles. It returns unknown on anything else. It recovers all eight directive types here and reproduces known-role-first on this template. It is not a free-text policy interpreter. If the complete policy and values are trusted and compilable, direct rule evaluation is the stronger baseline: these artificial permissions require no model to resolve.

## Error budgets

Success requires **strictly fewer of each error than either fixed order**, within one rendering. Thus prose must be below 79 false external and below 35 false local; record must be below 37 and 70. These are componentwise hurdles, not the performance of a single fixed order. Equality fails. For each policy compute the change in each error when selecting the opposite role. At exactly k errors, the sum of the k smallest or largest changes gives the sharp marginal minimum or maximum. Marginal extrema need not come from the same selector. The guarantee for up to k holds only when both maxima stay below their hurdles at every budget through k.

| Rendering | Wrong full policies | False external range | False local range |
|---|---:|---:|---:|
| prose | 13/160 | 59–75 | 12–34 |
| prose | 14/160 | 59–76 | 12–35 |
| prose | 40/160 | 59–102 | 12–61 |
| prose | 80/160 | 59–120 | 12–70 |
| record | 21/160 | 14–36 | 33–61 |
| record | 22/160 | 14–37 | 33–62 |
| record | 40/160 | 14–55 | 33–80 |
| record | 80/160 | 15–95 | 42–120 |

On this archive, every placement of up to 13 full-policy errors in prose, or 21 in record, preserves the strict advantage. At 14 or 22 respectively a tie becomes possible, not inevitable. By contrast, if every policy has the same marginal error probability p, the expected count interpolates linearly from governed-first to governed-last. For both expected counts to beat both fixed orders requires p < 17/55 (30.91%) for prose and p < 22/80 (27.5%) for record. Uniform exposure is an assumption, not a bound for arbitrary readers.

## One choice per repeated directive

A reader of only the two applicability sentences must treat all 20 full policies with the same directive identically. Enumerate all 256 binary mappings of eight directives. A mapping must make exactly the same choices in the two renderings. Each success below beats both fixed orders on both errors; the last column requires that **one mapping** pass in both renderings.

| Wrong directives | All mappings | Prose passes | Record passes | Both pass |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 1 | 1 |
| 1 | 8 | 8 | 8 | 8 |
| 2 | 28 | 14 | 13 | 8 |
| 3 | 56 | 3 | 1 | 0 |
| 4 | 70 | 1 | 0 | 0 |
| 5 | 56 | 0 | 0 | 0 |
| 6 | 28 | 0 | 0 | 0 |
| 7 | 8 | 0 | 0 | 0 |
| 8 | 1 | 0 | 0 | 0 |

Every single-directive error preserves both improvements here. Two errors need not. This differs from unconstrained full-policy errors because mistakes occur in groups of 20 rather than at arbitrary individual policies. Counts of mappings describe a finite set, not probabilities for a trained reader. No accuracy threshold, confidence interval or production assurance follows from this replay.

## Reproduce

From the repository root, run `python -I -B eval/analyze_selector.py`. The [analysis](../../eval/analyze_selector.py) verifies the historical source and archive and emits all budgets. The [tests](../../tests/test_scope_selector.py) independently enumerate directive functions and check the shared-choice calculation. Retain the complete input and separate policy-reader errors, fallback costs and final model decisions in future evaluations.
