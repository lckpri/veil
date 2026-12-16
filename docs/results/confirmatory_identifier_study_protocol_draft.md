# Confirmatory identifier-masking study protocol (draft)

## Status

This is a prospective protocol draft for a future independent evaluation. It is not a preregistration, a completed study, or evidence that any deployment risk threshold is met. No confirmatory samples have been created or reviewed under this document. Before data collection, a named study owner must approve and time-stamp a frozen version, including the artifact hashes, sampling plan, annotation guide, and analysis script.

## Research question

On independently authored and independently annotated development-independent documents, does combining one 400-character entity-recognition pass with one 200-character pass reduce the probability that a document retains at least one complete, labeled identifier, compared with a single 200-character pass, under the same rules, organization-directory snapshot, model, and inference runtime?

This study evaluates identifier masking only. It does not test content-policy routing, semantic disclosure, contextual re-identification, upstream transmission, or legal compliance.

## Hypotheses and estimands

The primary comparison is the paired 400+200 two-pass union versus the single 200 pass, using one preselected GGUF model and fixed quantization. The primary outcome is the document-level indicator that at least one adjudicated identifier remains in the outbound-masked user text.

- Primary estimand: the absolute paired difference in the proportion of documents with at least one residual identifier, `two_pass - one_pass_200`. Negative values favor two passes.
- Primary test: two-sided exact McNemar test at alpha 0.05, using discordant documents; report both discordant counts and the risk difference.
- Primary interval: a two-sided 95% paired, source-family-cluster bootstrap interval for the absolute document-risk difference, with 10,000 resamples and a seed fixed in the signed analysis plan.
- Practical target: a reduction of at least 3 percentage points is the prespecified effect of practical interest. Statistical significance alone does not establish that this target was reached.

Secondary comparisons are 400 versus 200, and 400+200 versus 400. Secondary outcomes include labeled-span miss rate, miss rate by identifier type, documents cleared of all residuals, documents newly acquiring a residual, estimated unannotated replacements, p50/p90 latency, and token-generation work measured as the actual number of chunks. These analyses are secondary and will use Holm adjustment within the declared family of secondary hypothesis tests. Latency is descriptive unless a separate interleaved randomized timing protocol is approved.

If the study includes both 4B and 8B, select one as the primary model before the independent data are generated. The other is a secondary replication; do not select the primary model after seeing its confirmatory results.

## Sampling plan

Target 1,200 documents: 30 in each of 40 cells defined by:

`5 domains × 2 languages × 2 difficulty levels × 2 policy/content labels`.

The domains are finance, healthcare, legal, human resources, and software development. Difficulty levels, language rules, policy labels, document inclusion criteria, and target source-family counts must be finalized in the frozen sampling specification. Allocate equal cell counts for controlled comparison; these weights do not estimate real traffic prevalence.

Every document must be newly authored after protocol freeze from source families not represented in existing Veil development, blind, holdout, or hard-case corpora. A source family is a shared scenario, factual template, translation pair, entity combination, or other common construction process. Keep all related variants in one partition. Check exact and near-duplicate text, translated variants, template reuse, and reused entity/fact combinations before unblinding predictions.

Use independently created material rather than adapting prior Veil examples or error cases. Prefer multiple independent authors and source families per cell. Record source-family identifiers in a sealed research ledger; do not place raw text, entity values, or source identifiers in public benchmark output. If the only available material is synthetic, state that explicitly and avoid describing it as representative of real organizational traffic.

Do not use customer data, employee records, confidential documents, or an external text-generation API without separate explicit authorization and an approved data-handling plan. The default protocol is independently authored synthetic material processed locally.

## Annotation and reference standard

1. Give two trained annotators the frozen annotation guide and assign documents independently. Annotators must not see model outputs, masking results, model-specific errors, or each other's labels.
2. Label exact character spans, normalized identifier value where applicable, identifier type, sensitivity/policy label, and any ambiguity reason. Keep substantive-policy labels and identifier labels separate.
3. Compute and report span-level agreement, type agreement, and policy-label agreement before adjudication. Specify exact-match and partial-overlap rules in advance.
4. A third annotator adjudicates all span or policy-label disagreements while remaining blind to model results. Keep original judgments, adjudications, and exclusion reasons in the sealed ledger.
5. Freeze the adjudicated reference set before running any model. Do not resolve disagreements by looking at which answer improves a model score.
6. Audit a random sample of agreements as well as disagreements. Report the sample size, method, and discovered error rate; a disagreement-only audit cannot estimate overall annotation error.

## Directory and identifier context

Do not derive the only organization/person directory from each document's own gold labels. That setting leaks the answer into the masking configuration and is more favorable than many deployments.

Freeze and report at least two directory conditions:

- **No supplied directory:** only the generic rules and frozen local recognizer are active.
- **Independent partial directory:** entries come from a separately specified source and coverage process, not from the document text or adjudicated labels. Report directory coverage against the gold spans after the primary run is sealed.

An idealized oracle-directory analysis may be reported only as a separately labeled sensitivity analysis. It must not be presented as expected deployment performance. Do not adjust the primary directory after examining model misses.

## Frozen systems and run procedure

Before the first confirmatory inference call, archive and hash:

- Veil commit, detector, masking code, policies, domain configuration, and analysis script;
- GGUF file, quantization, tokenizer/runtime versions, llama.cpp build, and device/runtime metadata;
- model prompts, JSON schemas, temperature, context size, chunking rules, retry behavior, caches, and failure handling;
- directory snapshot and matching rules;
- sampling manifest, annotation guide, adjudicated labels, primary/secondary metrics, exclusion rules, and stopping conditions.

Run all configurations on the exact same ordered documents and same frozen directory. Clear result caches between lanes and disable disk result caching. Randomize or counterbalance lane order within hardware-safe blocks. If a resource guard interrupts a lane, retain completed files, log the measured guard values, and resume only under the same frozen protocol; do not silently drop difficult or slow documents.

Any invalid model output, recognition exception, resource stop, or incomplete document vector is a failed run, not a negative prediction. Preserve the reason and report failure counts. Analyze complete paired documents only if the frozen protocol explicitly permits partial completion; otherwise rerun the entire affected block after restoration and report both attempts.

## Scoring

For each document and each lane, retain only safe counts and ordered positions in the public report. The sealed scoring environment may retain text and spans under the approved research access controls.

- A span miss occurs when the predeclared exact-value and numeric-normalization rule finds the complete adjudicated identifier in the outbound-masked user content.
- A document has any residual if one or more labeled spans miss. This is the primary binary outcome.
- Score the same user-visible content on local and external routes; routing locally does not exempt a document from identifier scoring.
- Score replacement errors only against the frozen adjudicated spans and report ambiguous cases separately.
- Do not claim this detects partial identifiers, contextual re-identification, semantic disclosure, or all possible transformations unless those are separate prespecified outcomes.

## Statistical analysis

The document is the paired sampling unit. Where source-family variants are related, resample at source-family level and keep every related document together. Preserve the declared sampling strata and cohort weights; do not create bootstrap strata with a single cluster. If the realized design has singleton strata, report complete paired counts and exact discordance tests, but withhold the invalid bootstrap interval and explain the limitation.

For the primary document outcome report, in order:

- the 2×2 paired table (both clear, both with residuals, first-only residual, second-only residual);
- the absolute risk difference with a source-family-cluster bootstrap interval;
- the two discordant counts and exact two-sided McNemar p-value;
- the number of labels, documents, source families, exclusions, and failed runs.

For label-level misses, resample source families/documents as clusters and recompute the missed-label numerator and all-label denominator in every draw. Do not treat identifier spans as independent Bernoulli trials. Report absolute percentage-point differences and intervals.

Report all prespecified strata and all completed conditions, including unfavorable results. Avoid zero-risk language. Any confidence interval is conditional on this sampling frame and reference standard; it is not a production leakage guarantee.

## Power and sample-size rationale

The target of 1,200 documents gives 30 documents in each of 40 domain × language × difficulty × policy cells and 600 documents in each policy-label group. This is an initial design target, not a completed formal power analysis. Before freeze, estimate discordance and source-family intraclass correlation using a separate pilot that is not reused in the confirmatory set. Calculate power for the primary 3-percentage-point practical effect, account for source-family clustering and the exact paired design, and increase the target if required. Do not inspect confirmatory outcomes to decide when to stop.

If practical constraints prevent the planned size, revise the target and power calculation before collecting or unsealing confirmatory model predictions. Label the resulting study as underpowered if the frozen design cannot reliably assess the stated practical effect.

## Deviations and release criteria

Maintain a dated deviation log. Any post-freeze change to data, labels, code, prompts, models, directories, or primary analysis invalidates the confirmatory status of affected results; a changed protocol requires a new independent sample for confirmation.

Release only aggregate counts, hashes, protocol/code versions, and analysis outputs that do not expose raw documents, identifiers, source-family keys, customer material, credentials, private server paths, or host aliases. Describe the work as a synthetic or independently authored research evaluation, name its limitations, and state that it does not establish zero leakage or regulatory compliance.
