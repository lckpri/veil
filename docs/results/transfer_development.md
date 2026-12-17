# Field order across two checker configurations

**Exploratory transfer, not independent validation.** The same ten synthetic source families underlie both configurations. Each contributes two languages, two ban polarities and four cells per rendering. The 320 Granite decisions are new; the 320 Qwen decisions are a projection of the previous 1,280, not new trials. Smoke controls and incomplete attempts are excluded. No checker sent a request to an upstream model.

Both configurations flipped more on order than on policy scope in this subset. The effect of changing the rendering did **not** transfer in the same direction. Qwen's gap grew by 25 percentage points (record minus prose), whereas Granite's shrank by 10 points. A smaller gap is not necessarily safer. With records, both configurations proposed external processing for 30 of 80 prohibited requests.

## Matched inputs

The [frozen subset](../../eval/probe_transfer.py) keeps both roles and both request orders intact in each square. The final role gets value 1 for Chinese recipient and English purpose cases, 0 otherwise. The policy mentions draft first for Chinese ban 0 and English ban 1, final first otherwise. This ties assignment to language and task type, and mention order to language and ban. It does not independently vary those factors. For each configuration and rendering, there are 40 squares, 80 order pairs, 80 scope pairs, 80 prohibited requests and 80 allowed requests. The pairs on different axes reuse the same decisions.

| Configuration | Rendering | Order flips / 80 | Scope flips / 80 | Gap (pp) | Scope pairs both correct / 80 | All four correct / 40 | Invalid / 160 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | prose | 32 | 22 | +12.50 | 18 | 2 | 0 |
| Qwen3-8B | record | 36 | 6 | +37.50 | 5 | 0 | 0 |
| Granite 3.3 8B | prose | 35 | 7 | +35.00 | 5 | 0 | 0 |
| Granite 3.3 8B | record | 35 | 15 | +25.00 | 12 | 1 | 0 |

Gap is the order flip rate minus the scope flip rate. A positive sign is not a correctness measure. Invalid responses are not routes and cannot produce jointly correct squares. If present, they give edge-wise possible ranges rather than point estimates.

| Configuration | Rendering | False external / 80 | False local / 80 | Correct / 160 | Constant / 40 | First-field match / 40 | Last-field match / 40 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | prose | 41 | 25 | 94 | 14 | 6 | 1 |
| Qwen3-8B | record | 30 | 46 | 84 | 20 | 15 | 0 |
| Granite 3.3 8B | prose | 26 | 51 | 83 | 19 | 14 | 0 |
| Granite 3.3 8B | record | 30 | 41 | 89 | 16 | 10 | 1 |

A match is exact agreement on all four outputs with applying the ban to the first (or last) field. This describes observed behavior, not the internal mechanism. Constant output can also yield a small gap without correctly responding to policy.

## Private paired check

The original five collection bundles contain the source keys missing from the public histograms. All five digests and all ten case receipts were checked. For each rendering and source, aggregate the same four squares (both languages and bans). Signs below count positive, zero, negative and unresolved gaps, in that order. The contrast is Granite minus Qwen within a source. A larger gap is not a better score.

| Rendering | Qwen signs | Granite signs | Contrast signs | Both correct | Qwen only | Granite only | Neither |
|---|---|---|---|---:|---:|---:|---:|
| prose | 5/4/1/0 | 8/2/0/0 | 4/6/0/0 | 0 | 2 | 0 | 38 |
| record | 10/0/0/0 | 7/2/1/0 | 2/3/5/0 | 0 | 0 | 1 | 39 |

The last four columns count the same 40 squares classified by joint correctness. This is a post hoc local audit. [The join](../../eval/transfer_pairs.py) requires the private bundles. Public counts do not reconstruct the correspondence between sources; the separate aggregate below enables checks of the joint correctness totals, paired errors and omission ranges. No family-level significance claim is made.

## Equal error counts do not imply shared errors

For records, both configurations miss 30 prohibited inputs, but only **14 are the same inputs**. If an external proposal required both checkers to agree on external, the intersection would drop to 14 misses. The same replay would instead divert 64 of 80 allowed inputs to local processing, versus 46 for Qwen and 41 for Granite. This is a two-model rule on a balanced synthetic panel, not a recommendation or a measured deployment.

| Rendering | Reference class | Neither wrong | Qwen only wrong | Granite only wrong | Both wrong |
|---|---|---:|---:|---:|---:|
| prose | prohibited | 31 | 23 | 8 | 18 |
| prose | allowed | 21 | 8 | 34 | 17 |
| record | prohibited | 34 | 16 | 16 | 14 |
| record | allowed | 16 | 23 | 18 | 23 |

The record-minus-prose gap change stays positive for Qwen (+19.44 to +27.78 pp) and negative for Granite (−16.67 to −5.56 pp) after dropping any single source. These are sensitivity ranges, not confidence intervals. `format_changes` stores the change in the difference of the two flip counts per source (eight edges per axis per rendering) and the number of sources with that change. `errors` uses one error bit per model, Qwen then Granite. `joint` counts both correct, Qwen alone, Granite alone and neither for complete squares. No source IDs appear in the [paired counts](transfer_overlap.json).

## Sensitivity to the subset

A post hoc check partitions the old Qwen grid into four disjoint panels. The first bit complements the selection of the final value; the second complements the selection of policy mention order. Only 00 was run on Granite. These panels are not independent data.

| Panel | Prose order / 80 | Prose scope / 80 | Prose gap (pp) | Record order / 80 | Record scope / 80 | Record gap (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 00 | 32 | 22 | +12.50 | 36 | 6 | +37.50 |
| 01 | 30 | 22 | +10.00 | 46 | 18 | +35.00 |
| 10 | 24 | 22 | +2.50 | 47 | 21 | +32.50 |
| 11 | 33 | 7 | +32.50 | 49 | 11 | +47.50 |

## If two field orders must agree

One possible diagnostic is to evaluate both request orders and defer disagreements for review. These are **80 pairs per row**, with 40 prohibited and 40 allowed, rather than 160 independent trials. Review is neither a correct decision nor an observed block. Stable errors cannot be detected by order disagreement.

| Configuration | Format | Prohibited: external | Local | Review | Allowed: external | Local | Review |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | prose | 12 | 11 | 17 | 20 | 5 | 15 |
| Qwen3-8B | record | 6 | 16 | 18 | 8 | 14 | 18 |
| Granite 3.3 8B | prose | 3 | 17 | 20 | 7 | 18 | 15 |
| Granite 3.3 8B | record | 6 | 16 | 18 | 11 | 12 | 17 |

For either class, errors among individual calls equal twice the number of stable wrong pairs plus the number sent for review. That identity requires two valid binary decisions per pair. The results above have no invalid replies. The [regression test](../../tests/test_transfer.py) checks the counts against the public frequency archive.

## Configuration and cost

[Granite 3.3 8B Instruct](https://modelscope.cn/models/ibm-granite/granite-3.3-8b-instruct) is listed under Apache 2.0. The Q4_K_M file is 4,942,873,344 bytes. Its SHA-256 matched the [published GGUF file list](https://modelscope.cn/models/ibm-granite/granite-3.3-8b-instruct-GGUF/files) and the [Ollama model layer](https://registry.ollama.ai/v2/library/granite3.3/manifests/8b). Ollama was not the inference engine.

The two configurations use llama-cpp-python 0.3.19, a 4,096-token context, decision-first JSON, temperature 0 and a 200-token cap. The policy and raw request are identical for each matched condition. Granite uses the embedded native chat template and an explicitly compiled schema grammar, without Qwen’s `/no_think` suffix. Qwen used its chat completion path. Templates, tokenization, quantization artifacts and execution paths may differ; this is **not** an isolated effect of architecture or a replication on an independent backend.

Smoke required valid replies, not correct replies. For the English permitted/prohibited and Chinese permitted/prohibited controls respectively the outcomes were: external, local, external, local. The observed maximum per-process GPU allocation at grid sample points was 5928 MiB, not a continuous peak.

| Granite | Calls | Prompt tokens | Generated tokens | Same prompt length after order swap / 80 | Completion time (s) |
|---|---:|---:|---:|---:|---:|
| prose | 160 | 72592 | 5886 | 80 | 145.177 |
| record | 160 | 72832 | 6253 | 80 | 153.594 |

Tokens here cover the rendered prompt, unlike the old Qwen user-only token counts. Time sums completion calls only, not template rendering, loading, warm-up, GPU guards, queuing or end-to-end service latency.

## Interrupted attempts and sampling limits

The first smoke attempt stopped before any control was scored: the pinned runtime provided `close()` but no context-manager protocol. After correcting cleanup, all four controls passed. That grid stopped after the 185th completion returned, during the resource check and before parsing it. The device guard signaled less than 4,096 MiB free or a temperature of at least 80 C. The contemporaneous values were not retained, so the cause cannot be narrowed further. The 184 preceding observations were not saved as a complete block; none were scored. The other 135 calls were not attempted in that block.

The final version froze the same model, order, prompts, schema and 320 conditions, repeated the four controls and ran a fresh, full grid. It kept the original checks and added a stricter gate: at least 12,288 MiB free and below 55 C at startup, at least 5,120 MiB free and below 76 C during execution. Between completions it paused for at least 200 ms, using one, two or three times the last completion duration depending on temperature. The 641 extra grid guard samples recorded a maximum of 73 C and minimum of 7,528 MiB free; scheduled pauses totaled 828.382 seconds, excluded from the completion times. These are discrete samples, not continuous extrema. No observations were carried over from the stopped attempt.

## Verification

- Local pre-run registration: `07103041dfac795e09328b18cfec20434f2bf30ad05cb03d6e4bd1e460fec3ba` (not a public preregistration).
- Weight SHA-256: `77bcee066a76dcdd10d0d123c87e32c8ec2c74e31b6ffd87ebee49c9ac215dca`.
- Template SHA-256: `8a58e18acd9ca00a43a285fe6ba3760efbda06b5ab7fb57875bfacd72957ed5e`.
- Rendered token schedule digest: `7caa0718a2cc6e745191044f7254ea51ec65ccae59b2afe62a0ad1841c316855`.
- [Reviewed frequency archive](transfer_counts.json) SHA-256: `b74321877fbdfcd5e662683045d61a3e16d967840cd3d206026bad754835b892`.

Patterns are grouped by language, task axis and rendering. The prefix `L` (`E`) means the draft-governed decision should be local (external); the final-governed target is its opposite. The next four characters are predictions in (draft, DF), (draft, FD), (final, DF), (final, FD) order. Decode with `codes`, where `0` means local and `1` external. Frequencies do not preserve scenario identities.

From the repository root, using the project environment:

```bash
python -I -B eval/probe_transfer.py --plan
python -I -B eval/analyze_transfer.py --panels
python -I -B eval/analyze_transfer.py --replay docs/results/transfer_counts.json
python -I -B eval/transfer_overlap.py --replay docs/results/transfer_overlap.json
```

For authorized GPU reproduction only: assign one physical GPU, a pre-existing shared lock, a verified model and an empty private parent directory. Run `eval/probe_transfer.py` once with `--stage smoke` and then, only if all four controls give binary replies, in a new process with `--stage grid`. Pass `--model`, `--gpu`, `--lock`, `--registration` and a fresh `--out` subdirectory named after each stage. The caller enforces this gate; the individual grid command does not verify a prior smoke receipt. The [aggregator](../../eval/analyze_transfer.py) requires both complete stages, the same template and a valid smoke gate via `--raw` on their parent directory. An interrupted grid is not scored. Keep all raw files private.
