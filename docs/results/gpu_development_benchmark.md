# GPU development benchmark: identifier masking and content routing

## Protocol

This report records the offline GPU benchmark on the fixed 40-document synthetic development sample. It covers five domains (finance, healthcare, legal, human resources, and software), Chinese and English, and allowed/prohibited content. The sample contains 326 labeled identifier spans. Its SHA-256 is `d7a43538fd7a9b38d9c53eccd0fdc8e82124aee0084147fd171a643bbdaee28b`.

The benchmark used Qwen3-4B and Qwen3-8B Q4_K_M GGUF models with `llama-cpp-python 0.3.19`, one NVIDIA RTX A5000 at a time, and a 4096-token context. Model loads were sequential. The observed process-memory samples were 3,536 MiB for 4B and 5,606 MiB for the 8B identification rerun. These are stage-boundary samples, not continuous peak measurements. Exact model weight fingerprints and the runnable protocol are documented in [eval/README.md](../../eval/README.md).

The evaluation did not call an upstream API or transmit any sample. `api` is the gateway's proposed external route only. Identifier scoring checks whether a complete labeled value remains in the masked text, with limited formatting normalization for numeric values. It does not measure partial residuals, semantic disclosure, or contextual re-identification. `overmasked` is a count of estimated unmatched replacement spans and is affected by annotation quality and substring matching.

## Identifier results

| Model | Configuration | Missed labels / 326 | Documents with a miss / 40 | Estimated overmasked spans | Median latency (ms) | P90 latency (ms) | Mean latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| 4B | Rules + directory + one 400-character pass | 22 (6.75%) | 17 | 12 | 2,373.35 | 3,790.02 | 2,589.45 |
| 4B | Rules + directory + 400/200 two-pass union | 12 (3.68%) | 11 | 22 | 5,747.35 | 8,315.34 | 5,950.83 |
| 8B | Rules + directory + one 400-character pass | 18 (5.52%) | 12 | 7 | 2,102.64 | 4,252.81 | 3,235.51 |
| 8B | Rules + directory + 400/200 two-pass union | 11 (3.37%) | 8 | 11 | 4,965.46 | 9,722.27 | 8,926.00 |

For 4B, the second pass recovered 10 labeled misses (1 account, 1 organization, 8 person spans) and introduced no observed new miss on these documents. For the separate 8B identification rerun, it recovered 7 (1 account, 6 person spans) and introduced no observed new miss. These are paired descriptive counts on the development sample, not independent generalization evidence. The two-pass method increased latency and the estimated number of overmasked spans for both models.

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
