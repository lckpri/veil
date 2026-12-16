# Content-classifier input and output-order study

## Scope

This report records an exploratory, local-only diagnostic of Veil's content classifier. It asks whether the classifier's decision changes when it receives the complete masked user request or only its masked body, and when the constrained JSON output places the decision first or a short reason first.

The study used two Qwen instruction models in Q4_K_M GGUF format: Qwen3-4B and Qwen3-8B. Each run used the same fixed masked input within a cohort and model, the existing policy text, the same classifier implementation, `max_tokens=200`, temperature 0, and the `/no_think` path. The experiment did not collect hidden reasoning, call an upstream API, send data outside the local evaluation process, or change the production gateway.

The `full` view contains the complete user request constructed by the evaluation harness, including its task text, separators, and output-format instruction. The `body` view contains only the masked document. Therefore this contrast measures the complete packaging change as a whole; it does not isolate the task instruction from separators or the output-format suffix. The `reason` order changes the prompt's JSON example and the schema's required/property order together. It is not an isolated test of one JSON token ordering.

## Data and execution

The two cohorts together cover all 99 documents in the existing `dev` and `hard_dev` splits, each document used once. They are development data that have supported prior project iterations, not an independent test set. The first cohort contains 40 documents (20 prohibited, 20 allowed). The second contains the remaining 59 documents (20 prohibited, 39 allowed); it has no duplicate full text with the first cohort. Both cohorts use fixed, deterministic masking from rules and each synthetic record's supplied directory. The same prepared masked inputs are used for both model sizes.

The first cohort ran conditions in this order: `full_decision`, `body_decision`, `body_reason`, `full_reason`. The second cohort reversed it: `full_reason`, `body_reason`, `body_decision`, `full_decision`. Each output file verified the requested JSON key order on every document. No condition had an error or missing decision. The GPU process ended with 13,461 MiB free in the reported device snapshot.

| Cohort | Documents | Prohibited | Allowed | Sample SHA-256 | Masked-input SHA-256 |
|---|---:|---:|---:|---|---|
| First | 40 | 20 | 20 | `d7a43538fd7a9b38d9c53eccd0fdc8e82124aee0084147fd171a643bbdaee28b` | `ee9583fad4e02dfa5aa6236e0f6b8316482ee9209bbe4bc31c9143706dc9bc69` |
| Remaining development documents | 59 | 20 | 39 | `5b9254b68efb32c70adb714a1be7c3ac17aca60c1265668158302a6b62844e90` | `1690f157da38fd1338dbed93a5f93979dc46c54375ad5f190d26df3665d4cfed` |

The local model implementation fingerprint was `02f6fba8ecb986cd1c3b86d8bd438d3ebe54c3d19c363fce278fea52752c5a65`. The model weight fingerprints were Qwen3-4B `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5` and Qwen3-8B `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`. The first-cohort probe code fingerprint was `41a0fdeb7ce0c5cd7e479d6f3f66fbe61212b256c2516ea442e327d014becf4`; the second-cohort probe fingerprint was `0c55391993b2cf622c5d5622240fec48d59c4905c3d30c047e8669fdbfd476d8` (which added remaining-cohort selection and reversed-order support). Runs used `llama-cpp-python 0.3.19` and one NVIDIA RTX A5000 at a time; observed per-process memory samples peaked at 3,532 MiB for 4B and 5,616 MiB for 8B. The driver/runtime were CUDA 12.4 compatible. Models ran sequentially, not concurrently. Private manifests contain additional host-specific details and are not part of this public report.

## Results on all 99 development documents

A prohibited miss is a prohibited document classified for external routing. An allowed-local count is an allowed document classified for local handling. These are document counts, not identifier-level leak rates. The two cohorts are combined descriptively because together they cover this development corpus; these totals do not estimate performance on future traffic.

| Model | Condition | Prohibited sent external / 40 | Exact 95% CI | Allowed sent local / 59 | Exact 95% CI | Median latency (ms) | P90 latency (ms) |
|---|---|---:|---:|---:|---:|
| 4B | Full, decision first | 32 / 40 | 64.4–90.9% | 0 / 59 | 0–6.1% | 781.87* | 1806.96* |
| 4B | Body, decision first | 11 / 40 | 14.6–43.9% | 4 / 59 | 1.9–16.5% | 905.55† | 1416.22† |
| 4B | Body, reason first | 0 / 40 | 0–8.8% | 51 / 59 | 75.0–94.0% | 931.17† | 1835.61† |
| 4B | Full, reason first | 1 / 40 | 0.1–13.2% | 50 / 59 | 73.0–92.8% | 820.76† | 1653.73† |
| 8B | Full, decision first | 10 / 40 | 12.7–41.2% | 6 / 59 | 3.8–20.8% | 830.26* | 1234.53* |
| 8B | Body, decision first | 1 / 40 | 0.1–13.2% | 7 / 59 | 4.9–22.9% | 931.27† | 1299.44† |
| 8B | Body, reason first | 0 / 40 | 0–8.8% | 46 / 59 | 65.3–87.7% | 934.53† | 1190.57† |
| 8B | Full, reason first | 2 / 40 | 0.6–16.9% | 40 / 59 | 54.4–79.4% | 898.24† | 1049.30† |

`*` Latency comes from the 40-document first cohort. `†` Latency comes from the 59-document second cohort. Latency was measured per classifier call; these values should not be compared as if they came from one randomized, interleaved timing run. They exclude masking, gateway overhead, network, model loading, and answer generation. The displayed two-sided Clopper–Pearson intervals treat documents as independent Bernoulli trials; they are descriptive uncertainty summaries for this synthetic development sample, not production risk guarantees.

For the full 99-document paired development comparison, a stratified document bootstrap was run within domain × language × content-label groups (minimum three documents per stratum), with 20,000 draws and fixed seed 20261216. Body-decision minus full-decision change in prohibited-miss rate was −52.5 percentage points for 4B (95% percentile interval −65.0 to −40.0) and −22.5 points for 8B (−32.5 to −12.5). The allowed-local-rate changes were +6.8 points for 4B (1.7 to 13.6) and +1.7 points for 8B (−6.8 to 11.9). These intervals describe bootstrap sensitivity within this development corpus; they do not account for sample-generation, labeling, or source-family uncertainty.

Changing decision-first to reason-first reduced prohibited-miss rates by 77.5 points for 4B on the full view (95% interval −90.0 to −65.0) and 27.5 points on the body view (−37.5 to −17.5). For 8B, the changes were −20.0 points on the full view (−30.0 to −10.0) and −2.5 points on the body view (−7.5 to 0.0). The corresponding increase in allowed-local rate was large: 4B +84.7 points on full (76.3 to 93.2) and +79.7 on body (69.5 to 88.1); 8B +57.6 on full (45.8 to 67.8) and +66.1 on body (55.9 to 76.3).

The first cohort's paired full-vs-body decision comparison found that body-only checking caught 11 additional prohibited documents for 4B and 5 for 8B, while it sent one additional allowed document local for each model. No prohibited document was caught by full-request decision checking alone in that cohort.

In the remaining 59 documents, body-only decision checking caught 10 prohibited documents missed by full-request decision for 4B, and 4 for 8B. It also sent 3 additional allowed documents local for 4B and 4 for 8B. For 8B, full-request and body-only decisions each sent four different allowed documents local; thus their OR combination retains both sets.

The paired development analysis implies no observed cases where the full view alone caught a prohibited document that the body view missed. This is a property of this fixed sample, not evidence that full-request content can be omitted; the full request includes real task text that may itself contain sensitive content.

## Offline combined decision rule

The exploratory rule `full_decision OR body_decision` treats a document as local if either view says local. This was computed by combining saved decisions after inference; the combined path was not run through the gateway and its end-to-end latency was not measured.

| Model | Full decision misses | OR misses | Prohibited recovered by OR | Full decision allowed-local | OR allowed-local | Added allowed-local documents |
|---|---:|---:|---:|---:|---:|---:|
| 4B | 32 / 40 | 11 / 40 | 21 | 0 / 59 | 4 / 59 | 4 |
| 8B | 10 / 40 | 1 / 40 | 9 | 6 / 59 | 11 / 59 | 5 |

For the pooled 99-document paired development data, the OR rule changed the prohibited-miss rate by −52.5 points for 4B (95% bootstrap interval −65.0 to −40.0) and −22.5 points for 8B (−32.5 to −12.5). The allowed-local rate changed by +6.8 points for 4B (1.7 to 13.6) and +8.5 points for 8B (1.7 to 15.3). The OR does not improve prohibited misses beyond body-only in this dataset; for 8B it preserves four allowed cases caught only by the full view, at a cost of five more allowed cases routed local than full-decision alone.

The direction of the first-cohort result repeated in the second cohort: body checking added prohibited catches for both models, with some increase in local handling of allowed documents under the OR rule. The exact gains differed by cohort. For 8B in the second cohort, body-only decision checking alone had the same prohibited-miss count as the OR, but the OR also retained four allowed cases caught only by the full view. This is why the complete request check should not be discarded based on these results.

The reason-first conditions had fewer prohibited misses but substantially increased local routing of allowed documents. Across all 99 documents, 4B reason-first results routed 50–51 of 59 allowed documents local, and 8B routed 40–46 local. A high-recall operating point with this level of normal-request impact is not evidence of a useful production policy by itself.

## Interpretation limits

- The data are synthetic development examples, not customer traffic or an independent holdout. The results establish sensitivity on this corpus only.
- The data generator supplies both text and labels, and the entity directory is derived from each document. Label independence and real-world directory coverage have not been established.
- Each cohort has only 20 prohibited documents. Zero observed misses still leaves considerable uncertainty; under an independent binomial model the two-sided exact 95% interval for 0/20 extends to about 16.8%. That model is not a production risk guarantee.
- Conditions were run sequentially, with their order reversed between cohorts. Order reversal is a useful diagnostic, but it does not remove all run-to-run or hardware effects.
- The two factors change multiple prompt/schema details at once. A follow-up must independently vary task instructions, separators, suffixes, schema order, and prompt-example order.
- The proposed OR route adds a second classifier invocation for requests that would otherwise be released. Its operational latency, failure handling, and policy integration remain unmeasured.
- This experiment did not assess identifier masking quality, contextual re-identification, real data transmission, or the full gateway's end-to-end performance.

These findings motivate a controlled follow-up on independently authored and independently annotated data. Before any confirmatory evaluation, freeze the data source, policies, model files, prompts, decision rule, metrics, and analysis plan. Report prohibited misses and allowed-local handling together, and retain the full-request view when testing a combined rule.
