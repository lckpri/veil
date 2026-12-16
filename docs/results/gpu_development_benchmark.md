# GPU development benchmark: identifier masking and content routing

## Protocol

This report records the offline GPU benchmark on the fixed 40-document synthetic development sample. It covers five domains (finance, healthcare, legal, human resources, and software), Chinese and English, and allowed/prohibited content. The sample contains 326 labeled identifier spans. Its SHA-256 is `d7a43538fd7a9b38d9c53eccd0fdc8e82124aee0084147fd171a643bbdaee28b`.

The benchmark used Qwen3-4B and Qwen3-8B Q4_K_M GGUF models with `llama-cpp-python 0.3.19`, one NVIDIA RTX A5000 at a time, and a 4096-token context. Model loads were sequential. The observed process-memory samples were 3,536 MiB for 4B and 5,606 MiB for the 8B identification rerun. These are stage-boundary samples, not continuous peak measurements. See the [weight fingerprints](policy_input_order_development.md#data-and-execution) and the [runnable protocol](../../eval/README.md).

The evaluation did not call an upstream API or transmit any sample. `api` is the gateway's proposed external route only. Identifier scoring checks whether a complete labeled value remains in the masked text, with limited formatting normalization for numeric values. It does not measure partial residuals, semantic disclosure, or contextual re-identification. `overmasked` is a count of estimated unmatched replacement spans and is affected by annotation quality and substring matching.

## Identifier results

| Model | Configuration | Missed labels / 326 | Documents with a miss / 40 | Estimated overmasked spans | Median latency (ms) | P90 latency (ms) | Mean latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| 4B | Rules + directory + one 400-character pass | 22 (6.75%) | 17 | 12 | 2,373.35 | 3,790.02 | 2,589.45 |
| 4B | Rules + directory + 400/200 two-pass union | 12 (3.68%) | 11 | 22 | 5,747.35 | 8,315.34 | 5,950.83 |
| 8B | Rules + directory + one 400-character pass | 18 (5.52%) | 12 | 7 | 2,102.64 | 4,252.81 | 3,235.51 |
| 8B | Rules + directory + 400/200 two-pass union | 11 (3.37%) | 8 | 11 | 4,965.46 | 9,722.27 | 8,926.00 |

In a separate paired chunk-size ablation on the same 40 documents, the 400-character pass created 62 input chunks, the 200-character pass created 120, and the combined 400/200 pass created 182. The saved 4B report was independently verified (62,360 bytes; SHA-256 `2c0fb98b628a16be49cfa31c9662683e61883dc18fa88c3c96e895fde9277f13`); the 8B report SHA-256 is `c31fb0b071b9f1d97fa6cd7255d54afdd4e5a43b2fa76f6057295f3e2f15bb9f`.

| Model | Passes | Missed labels / 326 | Documents with any miss / 40 | Estimated unmatched values* | Median (ms) | P90 (ms) | Mean (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| 4B | 400 | 22 | 17 | 12 | 2,363.50 | 3,722.15 | 2,547.32 |
| 4B | 200 | 13 | 11 | 17 | 3,303.14 | 4,919.23 | 3,421.54 |
| 4B | 400 + 200 | 12 | 11 | 22 | 6,126.50 | 8,477.62 | 6,172.21 |
| 8B | 400 | 18 | 12 | 7 | 2,143.64 | 4,344.60 | 3,327.23 |
| 8B | 200 | 14 | 10 | 9 | 2,955.75 | 5,719.11 | 5,218.53 |
| 8B | 400 + 200 | 11 | 8 | 11 | 5,067.96 | 9,934.42 | 9,128.05 |

\* `overmasked` estimates unmatched **values**, not span-level false positives. The [scorer](../../eval/scoring.py) uses distinct vault keys found in the body, drops keys contained in longer matches, and checks normalized substring overlap with the labels. Repetitions and partial overlaps can therefore be misrepresented. Per-document counts support comparisons of the estimate, but cannot identify which individual replacements changed.

Only the ablation above retained document vectors. The following percentile intervals use 10,000 paired document draws (seed 20261215), stratified by domain, language and content label. Each stratum has only two documents. Exact two-sided McNemar p-values refer to document status, not to label counts, and are unadjusted exploratory comparisons. This run measured 3,520 MiB (4B) and 5,606 MiB (8B) at sampled process-memory maxima. Chunk counts exclude possible retries; they are not token counts.

For 4B, the 400/200 combination recovered 10 labeled misses versus a single 400 pass (1 `ACCOUNT`, 1 `ORG`, 8 `PERSON`), introduced none, and changed six documents from at least one miss to clear (none regressed; 11 still had misses; exact McNemar p=0.03125). The label-miss-rate change was −3.07 percentage points (95% paired bootstrap interval −4.56 to −1.54). Median latency rose by 3,763 ms.

For 8B, 400/200 recovered 7 labels versus 400 (1 `ACCOUNT`, 6 `PERSON`), introduced none, and cleared four documents with no regressions (eight still had misses; exact McNemar p=0.125). The label-miss-rate change was −2.15 percentage points (95% interval −3.43 to −0.90). Median latency rose by 2,924 ms (5,067.96 minus 2,143.64 ms in the ablation).

Relative to a single 200 pass, the combined method recovered only 1 additional label for 4B (`ORG`) and 3 for 8B (`ORG`, `PERSON` twice), with no introduced label misses. It cleared zero additional documents for 4B and two for 8B (exact McNemar p=1.0 and 0.50 respectively). The label-miss-rate changes were −0.31 points for 4B (95% interval −0.63 to 0.00) and −0.92 points for 8B (−1.86 to 0.00). Median latency rose by 2,823 ms for 4B and 2,112 ms for 8B. The combined pass also runs substantially more inference chunks (182 across the 40 cases).

Rules-only missed 112/326 labels and rules plus the sample-provided directory missed 54/326. Those baselines show that the synthetic per-document directory substantially helps this sample; it is an idealized directory source and does not establish real organization-directory coverage.

## 4B content-routing results

The following content groups used the same 40 documents and the real `Pipeline.prepare` path. The model's content decision ran on masked text. A document routed `local` was never sent externally; the evaluation reconstructed the masked request for identifier scoring.

| Configuration | Prohibited incorrectly routed external / 20 | Prohibited kept local / 20 | Allowed incorrectly kept local / 20 | External candidates / 40 | External candidates with any issue / candidates | Missed labels / 326 | Median latency (ms) | P90 latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4B fast content check | 18 | 2 | 0 | 38 | 24 / 38 | 13 | 6,916.96 | 9,985.40 |
| 4B cascade check | 18 | 2 | 0 | 38 | 24 / 38 | 13 | 7,576.88 | 10,611.43 |

The correct interpretation is that 18 of the 20 documents that should have stayed local were instead proposed for external routing. The classifier kept only two prohibited documents local. All 20 allowed documents were proposed for external routing in this sample.

Among the 38 external candidates, 24 had at least one measured problem: either prohibited content or a complete labeled identifier still present. Four documents had both. Six additional allowed documents had identifier misses without prohibited content. The union metric counts each candidate once. The sample contained no actual external transmission.

Cascade reviewed only two documents. The initial fast classifier had already passed the 18 prohibited cases, so those cases never reached review. Both reviewed cases became uncertain and were kept local. On this sample the cascade therefore did not correct the dominant failure mode.

## Incomplete 8B content run

An attempted full 8B content benchmark completed some earlier phases but stopped during cascade after a device-headroom guard fired. That run did not produce a complete report, so no 8B fast/cascade result or paired content comparison is reported here. The old guard message did not record whether temperature, free memory, or both triggered it. A later standalone 8B identification run completed and produced the identification results above; it did not run content classification or the concurrent-pair phase.

## Limits and next experiment

The sample is synthetic development data and has already supported other project work. It is not a fresh blind test, production traffic, or an independent estimate of leakage risk. Per-document directory information comes from the same synthetic records. The 40-document design has only 20 prohibited documents, so even zero observed events would leave wide uncertainty; a two-sided exact 95% interval for zero of 20 extends to about 16.8% under an independent-binomial assumption. Earlier saved benchmark JSON did not contain per-document vectors, so paired bootstrap intervals cannot be reconstructed for these historical runs.

The GPU results suggest that two-pass recognition can reduce labeled identifier misses on this development sample, with higher latency and more estimated overmasking. The content-routing result shows that high identifier recall alone is insufficient: a policy classifier can still propose prohibited documents for external routing. A confirmatory study should use independently authored, independently labeled documents; freeze model, policy, masking configuration, scoring, and decision thresholds in advance; report prohibited misses alongside allowed-local handling; and preserve complete per-document records for paired analysis. The separate [input and output-order study](policy_input_order_development.md) investigates the classifier behavior without changing production routing.
