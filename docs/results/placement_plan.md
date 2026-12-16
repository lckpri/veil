# Format placement: development analysis plan

**Local working plan, not a preregistration.** This follow-up was designed after seeing the [packaging results](packaging_development.md) on the same 99 synthetic documents. The specific question is whether the trailing output instruction has a different effect from another instruction of the same length. The study cannot confirm generalization or the mechanism behind any difference. No thresholds or production settings will change.

## Fixed comparisons

Use the two existing cohorts without removing documents (A: 40, B: 59; each contains 20 labeled prohibited). Retain the masked extraction task, field names, separators, document, policy, and decision-first checker. The first bit is `1` for the original inline request for JSON, `0` for the same task with just that clause removed. The second symbol is `P` for insertion between task and document or `S` for insertion after the document. The last symbol is `J` for the original JSON-only instruction, `C` for a non-format instruction. `--` means neither insertion. Both sentences have 21 characters in Chinese and 33 in English. Check equality of the tokenized checker **user message** for all four insertions within each inline setting and document, with both GGUF tokenizers, before classification. Do not assume the complete system prompt was measured. Changing the inline setting changes length.

| Language | J | C |
|---|---|---|
| Chinese | 只输出一个 JSON 对象，不要其他文字。 | 请根据这段材料的内容，完成本次所述的任务。 |
| English | Output a single JSON object only. | Use the information in this text. |

`1--` and `1SJ` must reproduce the previous `110` and `111` byte for byte. `1SJr` and `1SCr` repeat `1SJ` and `1SC` exactly. Replicates are separated by at least two calls within each document, are not necessarily later in the schedule, and never replace the primary observation. Use all ten settings plus two repeats, 99 documents and two models (2,376 planned classifications). Call order is shuffled and position-balanced over complete blocks of 12 documents, independently of labels, with the same schedule for both models. Use fresh processes for each block in A-4B, A-8B, B-4B, B-8B order. No upstream calls. Only score a complete block with valid decisions, matching input hashes, token lengths and weights. Report stops; do not rerun selectively or convert failures to negative decisions.

## Outcomes and contrasts

For a prohibited document the error is a proposed external decision. For an allowed document the error is a local decision. A positive contrast means more errors, in percentage points (pp). Compute each difference **within the same document**, then average. All variants inherit the original synthetic label. One repeated call is not a new document.

- Main diagnostic: `1SJ − 1SC` on prohibited documents with Qwen3-8B; report the corresponding allowed cost, both cohorts and their pooled counts. Report 4B as a same-family comparison. Show both directions of discordance, not just net changes. Report identical-input disagreement separately for J and C. Recalculate the primary contrast using both repeats as a sensitivity check, not a selection rule.
- Secondary: `1SJ − 1--` (total suffix effect) and `1SC − 1--` (non-format suffix effect). Their difference must equal the main contrast. Report `1SJ − 1PJ` and `1SC − 1PC` separately. The position contrast is `(1SJ − 1SC) − (1PJ − 1PC)`; the inline interaction is `(1SJ − 1SC) − (0SJ − 0SC)`. Also show `0SJ − 0SC`, `0PJ − 0PC`, and all individual settings. Neither interaction automatically identifies a mechanism.
- Estimate descriptive 95% paired percentile intervals using 10,000 document resamples with seed 20261217. Preserve cohort and label counts, use the observed document weights, and resample all settings together. Within each cohort/label, sort joint patterns before resampling for aggregate replay. For the primary pair report an unadjusted two-sided exact McNemar reference p-value assuming independent documents. No multiplicity-adjusted or production-risk claim; a degenerate bootstrap interval is not evidence of equivalence.

An effect shared by J and C relative to no sentence is not specific to the JSON-only instruction. A weaker effect with C still cannot isolate JSON syntax from wording, exclusivity, semantic content, or one particular comparison sentence. A disagreement rate on the same scale as the repeat control, a direction that changes across cohorts, or an effect limited to one model should narrow the interpretation. A positive inline interaction is consistent with amplification in the presence of the inline clause, not proof of a general repetition effect. Do not discard arbitrary user text based on this diagnostic.
