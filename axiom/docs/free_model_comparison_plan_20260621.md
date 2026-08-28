# Free/Open-Weight Model Comparison Plan

Date: 2026-06-21

## Why This Is Needed

The project should not look like it depends on one language model. However, model comparison must be staged after the structure pipeline is fixed; otherwise, failures are hard to attribute. v84 gives a better fixed retrieval/structure path, so model comparison can now ask a cleaner question:

> Given the same structure-aware evidence package, which free/open-weight generator produces citation-grounded answers most reliably?

## Current Local Evidence

Existing v38 already compares two local Qwen models on a fresh holdout:

| Model | Final generation support | Unsupported refusal | Avg row latency |
| --- | ---: | ---: | ---: |
| Qwen/Qwen2.5-0.5B-Instruct | 0.400 | 1.000 | 2.88s |
| Qwen/Qwen2.5-1.5B-Instruct | 0.950 | 1.000 | 9.58s |

Interpretation:

- The same retrieval/evidence package can produce very different generation quality depending on model capacity.
- The 1.5B model is much better but slower.
- This supports the project framing that structure-aware retrieval is necessary but not sufficient for generation quality.

## Local Cache Inventory

Immediately available local instruct models:

| Model | Status | Use |
| --- | --- | --- |
| Qwen/Qwen2.5-0.5B-Instruct | cached | fast weak baseline |
| Qwen/Qwen2.5-1.5B-Instruct | cached | current small-model baseline |
| Qwen/Qwen2.5-7B-Instruct | cached | stronger local/GPU candidate if memory allows |

Other free/open-weight families such as Gemma, Phi, Mistral, Llama, EXAONE, or Solar-derived checkpoints should be treated as download/GPU candidates, not assumed-local assets. Before adding them to the final run, verify license/access, disk size, and whether they can run under the submission-time hardware constraints.

## Proposed v85 Experiment

Name:

- `linear_axiom_v85_free_generator_comparison`

Fixed inputs:

- processed root: `axiom/data/processed_exercise_anchor_guard_v0`
- retrieval/query path: v84 broad chunk bridge
- eval set: a compact subset of v83/v84 concept QA rows plus unsupported traps
- answer mode: generative, not evidence-only

Candidate model tiers:

| Tier | Models | Purpose |
| --- | --- | --- |
| immediate local | Qwen 0.5B, Qwen 1.5B | reproducible no-download comparison |
| local if memory allows | Qwen 7B | stronger free local candidate |
| GPU/download extension | Gemma/Phi/Mistral/Llama/EXAONE/Solar-family candidates | broader family comparison if hardware/time allows |

Metrics:

| Metric | Why |
| --- | --- |
| evidence package support | verifies retrieval/structure is fixed across models |
| raw generation support | measures model's first-pass groundedness |
| final generation support | measures after citation/repair gate |
| unsupported refusal | prevents confident out-of-scope answers |
| strict citation error | catches invented citations |
| latency and load time | matters for user-facing demo |
| Korean/English split | matches the bilingual use case |

## Reporting Framing

Use v85 to say:

> We did not merely try different models. We first fixed the document-structure bottleneck, then compared free generators on the same grounded evidence package.

Avoid saying:

> One model is universally best.

The honest expected result is a trade-off: smaller models are fast but fragile, while larger open models may improve grounded generation at higher latency/memory cost.

## Actual v85 Result

Artifacts:

- `axiom/src/axiom/free_generator_comparison_experiment.py`
- `axiom/data/eval_sets/linear_algebra_v85_free_generator_comparison_v0.jsonl`
- `axiom/scripts/run_linear_experiment_v85.sh`
- `axiom/scripts/run_linear_experiment_v85b.sh`
- `axiom/runs/linear_axiom_v85_free_generator_comparison/`
- `axiom/runs/linear_axiom_v85b_free_generator_comparison_k3/`

The first v85 run used a very narrow `selected_k=1` evidence package. It was useful as a failure diagnosis, not as the final comparison: evidence package support was only `0.750`, because general concept questions such as `What is a subspace?` and `What are the normal equations?` need a slightly wider local evidence window.

The v85b rerun fixed only that context-width bottleneck by using `selected_k=3`; retrieval/structure then reached evidence package support `1.000` for every loaded model. The remaining differences therefore measure generator behavior over the same grounded evidence.

| Model | Evidence package support | Final generation support | Unsupported refusal | Avg answer latency |
| --- | ---: | ---: | ---: | ---: |
| gpt2 | 1.000 | 0.000 | 1.000 | 2.06s |
| Qwen/Qwen2.5-0.5B-Instruct | 1.000 | 0.500 | 1.000 | 1.16s |
| Qwen/Qwen2.5-1.5B-Instruct | 1.000 | 0.750 | 1.000 | 3.36s |

Interpretation:

- Free/open-weight models are meaningfully different even when retrieval is fixed.
- GPT-2 is a useful negative control: it repeats prompt fragments and breaks under longer evidence contexts.
- Qwen2.5-0.5B is fast but fragile on citation-grounded concept explanations.
- Qwen2.5-1.5B is the best local free generator in this run, but still fails on strict `subspace` and `normal equations` rows, showing that structure-aware retrieval is necessary but not sufficient.
- The system-level safety gate remains important: unsupported questions were refused at `1.000` across all models.
