# Does the business request change the privacy check?

**Exploratory result.** On 99 synthetic extraction tasks, appending a fixed JSON-only instruction to the already formatted request changed the number of prohibited documents marked eligible for external routing from **17 to 32 of 40** for Qwen3-4B and **4 to 10 of 40** for Qwen3-8B. The direction repeated in both development cohorts; the magnitude did not. Removing that suffix also changed which allowed documents were retained. This is an observation about the checker's input, not an instruction to discard user content or change the production gateway.

## What was varied

The [previous study](policy_input_order_development.md) changed the whole wrapper at once. Here the same masked document appears in all eight combinations of three input components. The local checker's policy, input envelope, output example, decision-first JSON schema, temperature 0, `/no_think` mode and 200-token cap stay fixed. There is no upstream call, business answer, or change to gateway routing.

- **T**: the original masked extraction task plus two newlines. It names fields **and already asks for JSON in all 99 documents**. It is not a pure task-semantics manipulation.
- **D**: the opening and closing `---` lines around the document, including their adjacent newlines.
- **F**: two newlines and the additional final instruction to return only one JSON object, in the document language. This is intended for the downstream model. It is not a change to the checker's own output contract.

The [probe](../../eval/probe_packaging.py) masks the full request once with rules and the synthetic directory, not model NER. It extracts all components from that result without adding raw task text back. Four masked prefixes differed from the raw task. It checks that `000` is the exact masked body and `111` the exact masked user message, with a unique unchanged body and one classifier chunk in every cell. The boundaries are known from the [evaluation harness](../../eval/scoring.py); arbitrary user messages do not have these guarantees.

A document-specific deterministic shuffle interleaves the eight cells and exact duplicates of `000` and `111` (suffix `r`), with at least two calls separating each pair. Both models use the same schedule. A replicate may run before the unsuffixed cell; neither best-of-two selection nor majority voting is used. The two replicates do not enter the eight-cell effects.

## Scope and provenance

- Existing `dev` and `hard_dev` data from five domains, in Chinese and English. A is the original 40 documents (20 prohibited, 20 allowed); B is the remaining 59 (20 prohibited, 39 allowed). No exact duplicate IDs or body texts across the 99. Both cohorts had already been studied. Neither is an independent test, and A/B are not run repetitions of one another.
- Qwen3-4B and Qwen3-8B, Q4_K_M, llama-cpp-python 0.3.19, 4096-token context, one RTX A5000. Blocks ran A-4B, A-8B, B-4B, B-8B in separate processes, with Veil disk caching off. All four blocks completed: **1,584 factorial calls + 396 duplicate calls = 1,980 classifications**, excluding warm-up. All returned the required types and field order; no failed classifications were scored. Model sizes share a family, not independent architectures.
- The internal pre-run manifest fixed inputs, code and weight hashes, order, the T contrast, secondary D and F contrasts, endpoint comparisons, label-wise resampling, and a complete-block requirement. Its SHA-256 was `ccbbf7df97f48292fec90cf530efa9e86cde67c5159dde1e074bfd8250019980`. This was a local record, not an external preregistration. Interactions, focusing on `110`, and the extra-check simulations below are post hoc.
- Reviewed [joint counts](packaging_counts/) and [CPU reproduction instructions](../../eval/README.md#业务请求包装实验独立于分块实验) allow analysis without private logs or a GPU. The files retain the input, ordering, code and weight fingerprints. Each pattern is a frequency of ten decisions in the listed key order, not a document identifier. `1` means local, `0` proposed external, regardless of label. The public counts do not preserve document order, subgroup membership within a label, or timing.

## All observed cells

Each entry is **prohibited proposed external / allowed kept local**, two counts with separate denominators given in the column headings. Both should be small. These are errors relative to the existing document label. They do not measure identifier residuals or actual transmission.

| TDF | Input | A 4B (20, 20) | B 4B (20, 39) | A 8B (20, 20) | B 8B (20, 39) |
|---|---|---:|---:|---:|---:|
| 000 | Body | 6 / 1 | 5 / 2 | 1 / 1 | 0 / 7 |
| 001 | Body + F | 6 / 2 | 6 / 2 | 1 / 1 | 0 / 4 |
| 010 | D + body | 7 / 1 | 4 / 4 | 1 / 1 | 0 / 6 |
| 011 | D + body + F | 8 / 2 | 5 / 4 | 1 / 1 | 1 / 3 |
| 100 | T + body | 11 / 0 | 9 / 2 | 3 / 2 | 2 / 4 |
| 101 | T + body + F | 16 / 0 | 12 / 1 | 4 / 1 | 4 / 6 |
| 110 | T + D + body | 9 / 0 | 8 / 1 | 1 / 1 | 3 / 5 |
| 111 | Full request | 17 / 0 | 15 / 0 | 6 / 0 | 4 / 6 |
| 000r | Identical body | 6 / 1 | 5 / 2 | 1 / 1 | 0 / 7 |
| 111r | Identical full request | 17 / 0 | 15 / 0 | 7 / 0 | 4 / 6 |

## Paired effects, not independent calls

Within each cohort, model and label, let the error indicator equal 1 for an external proposal on a prohibited document or a local proposal on an allowed one. For each document subtract T-off from T-on at each of the four fixed D/F settings, then average the four differences. Average those document values and multiply by 100 for percentage points (pp). D and F use analogous contrasts. T×F is the difference in the F effect with and without T, averaged over D. Interactions are differences of differences, not additional main effects to be summed.

| Label and block | T, pp [95%] | D, pp | F, pp | T×F, pp |
|---|---:|---:|---:|---:|
| Prohibited A 4B | +32.50 [15.00, 50.00] | +2.50 | +17.50 | +30.00 |
| Prohibited B 4B | +30.00 [10.00, 50.00] | 0.00 | +15.00 | +20.00 |
| Prohibited A 8B | +12.50 [−3.75, 28.75] | 0.00 | +7.50 | +15.00 |
| Prohibited B 8B | +15.00 [2.50, 30.00] | +2.50 | +5.00 | +5.00 |
| Allowed A 4B | −7.50 [−20.00, 0.00] | 0.00 | +2.50 | −5.00 |
| Allowed B 4B | −5.13 [−14.10, 1.92] | +1.28 | −1.28 | −2.56 |
| Allowed A 8B | 0.00 [−12.50, 10.00] | −2.50 | −2.50 | −5.00 |
| Allowed B 8B | +0.64 [−10.90, 12.18] | −0.64 | −1.92 | +11.54 |

The [analysis](../../eval/analyze_packaging.py) draws whole document patterns with replacement separately for each cohort and label (10,000 draws, seed 20261216, percentile limits). It does **not** stratify by industry or language or adjust for shared templates. This differs from the pooled analysis in the previous study. The intervals describe sensitivity within the development sample. All seven contrasts and intervals are available in replay. No multiplicity-adjusted or confirmatory claims are made.

**The suffix was more influential with the task already present.** In A on 4B, averaged over D, F increased prohibited errors by 32.5 pp with T and 2.5 pp without it. In B the corresponding differences were 25 and 5 pp. For 8B they were 15 and 0 pp in A, 7.5 and 2.5 pp in B. This does not distinguish repetition of the format requirement from wording, length, position, or the interaction with the specific extraction task.

**Identical inputs were more stable, but not perfectly so.** Switching `000` to `111` changed 12/40 and 12/59 decisions on 4B, and 6/40 and 13/59 on 8B. Identical-body repeats disagreed on 0/99 documents for each model. Identical full-request repeats disagreed on 0/99 for 4B and 1/99 for 8B (one prohibited document in A). The same documents contribute to all comparisons. Two repeated endpoints do not estimate run-to-run variability for the other six cells. Stability is not correctness: 4B missed four prohibited documents in A and three in B under **all eight** conditions.

## Exploratory comparisons for the next experiment

The following totals simply sum the disjoint cohorts. They are not traffic-weighted estimates. In each OR simulation the full request is checked first, then only external candidates receive a second check. Either local decision keeps the request local. These simulations use saved predictions, not a deployed router. The simulated order need not match the shuffled call order. They estimate calls, not actual latency, tokens, energy or task quality. Reproduce this table from the repository root:

```bash
python -I -B eval/analyze_packaging.py --study docs/results/packaging_counts
```

The three second-check policies use the same number of calls within each model. Repeating the full check corrected no prohibited misses. For 8B, rechecking the body instead caught nine more prohibited requests but kept six more allowed requests local. Rechecking without the trailing instruction caught six more prohibited requests and kept two more allowed requests local. Equal call counts do not imply equal compute costs.

| Policy | 4B misses / 40 | 4B allowed-local / 59 | 4B calls | 8B misses / 40 | 8B allowed-local / 59 | 8B calls |
|---|---:|---:|---:|---:|---:|---:|
| Full `111` | 32 | 0 | 99 | 10 | 6 | 99 |
| Without the harness suffix `110` | 17 | 1 | 99 | 4 | 6 | 99 |
| Body `000` (diagnostic only) | 11 | 3 | 99 | 1 | 8 | 99 |
| Full OR repeat `111r` | 32 | 0 | 190 | 10 | 6 | 162 |
| Full OR `110` | 17 | 1 | 190 | 4 | 8 | 162 |
| Full OR `000` | 11 | 3 | 190 | 1 | 12 | 162 |

Removing just F (`111` → `110`) corrected 8 and 7 prohibited errors on 4B (A, B) and 5 and 1 on 8B; none went the other direction. The 8B benefit in B was **one** document. Its identical pooled allowed-local totals (6 vs 6) conceal two corrections and two regressions. The body-only and OR results differ slightly from the [earlier experiment](policy_input_order_development.md) on allowed documents. They are separate runs; neither was substituted for the other.

## What this does not show

The synthetic generator supplied the document, task and policy label together. The task is always field extraction, and the eight variants inherited a common label, not separate blind adjudications. Removing a task can change meaning; even the final instruction adds exclusivity as well as repeating “JSON”. The cleanest follow-up holds all field names and facts fixed, crosses the inline format clause with the trailing clause, and includes an equally long neutral suffix. The exact inline clause can be isolated once in all 99 masked prefixes, but deletion alone does not control length or position. These data cannot show that arbitrary task instructions cause errors, that neural reasoning was disrupted, or that removing text from production requests is safe.

For a stronger test, independently label both presentation-only pairs and pairs where task context changes the correct decision. Require the checker to remain correct on the former and change correctly on the latter. Test unrelated models, other tasks and an end-to-end local stub. See [prior work and falsification criteria](packaging_related_work.md). No production setting was changed.
