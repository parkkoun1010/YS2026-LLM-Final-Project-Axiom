# Automatic Structure Development Plan

This plan extends LinearAXIOM from a manual/audited registry prototype into a document-structure induction study.

## Revised Claim

LinearAXIOM should not be framed as a general-purpose PDF chatbot. The stronger claim is:

> Citation-grounded RAG over mathematical textbooks is bottlenecked by document structure induction. Section, exercise, concept, alias, and formula structure must be recovered before small or local LLMs can answer reliably.

## Why The Pivot Is Needed

- v35 showed that page/fixed chunking keeps text but loses downstream structure: full support stayed at `0.000`, while section/solution-style structure recovered section, exercise, role, and concept signals.
- v36 showed the unresolved bottleneck: naive automatic registry induction reached only `0.300` evidence support, compared with `1.000` for the manually audited registry.
- v37 showed that multilingual terminology is a structure problem before it is a generation problem: Korean/localized aliases recovered evidence support from `0.667` to `1.000`.
- v38/v39 showed a separate model-size and operations tradeoff: retrieval can be fixed while a 0.5B generator still fails, and longer/noisier contexts increase latency.
- v42 showed the parser/OCR bottleneck directly: OCR-like heading/exercise corruption dropped section and exercise anchors from `1.000` to `0.000`, while lightweight normalization recovered both to `1.000`.
- v43 narrowed the auto-registry bottleneck: parser-only phrase induction reached `0.500`, alias-seeded parser-induced locations reached `0.950`, and parser-validated section priors reached `1.000`.
- v44/v45 moved from synthetic corruption to real parser adapters. Strict parsing made `pypdf` and Poppler lose every solution-exercise chunk, but parser-robust inline heading recovery restored section/exercise anchors to `1.000` across PyMuPDF, pypdf, and Poppler.
- v46 showed the next bottleneck after parser recovery: parser-only phrase induction remains weak, English seeded validation does not transfer fully to Korean/mixed queries, and audited localized aliases remain the upper bound.
- v54 showed that even after formula-aware web integration, broader web top-1 auditing can expose product-facing structure errors: over-broad concept routing, invalid explicit section/exercise targets, and out-of-domain unsupported traps.
- v55 showed that the repaired web path is demo-ready on representative user-facing questions, while also exposing the operational distinction between cold-start model loading and warmed interaction latency.
- v56 validated the actual browser-visible Gradio path, closing the gap between backend audit and UI demo reliability.
- v57 showed a remaining automatic-structure bottleneck: figure axes, captions, dense tables, and numeric solution rows can contaminate section labels/titles even when downstream web QA is guarded.
- v58 closed that loop experimentally: suppressing contaminated metadata and repairing duplicate chunk IDs removed the structure contamination while preserving broad/demo web behavior.
- v59 moved the v58 guarded root into the default web runtime and verified that broad, demo, and contamination-trap audits still pass on the production default path.
- v60 tested whether free local small models can directly label parser-line structure. Qwen2.5-1.5B beat 0.5B, but model-only labels still over-produced structural labels on irrelevant lines; parser/rule guards eliminated those false structural labels while leaving recall as the next bottleneck.
- v61 tested the obvious context-window repair and found a negative result: raw neighboring parser lines reduced guarded structural recall for both models, so the next repair should use distilled parser features rather than raw context.
- v62 tested distilled parser-feature prompts. They improved Qwen2.5-1.5B guarded accuracy from 0.732 to 0.857 and structural recall from 0.688 to 0.833 without adding guarded false structural labels, but Qwen2.5-0.5B still degraded; the remaining failures are exercise-anchor rows.
- v63 repaired the remaining exercise-anchor failure mode by suppressing trailing-dot section/page headers before accepting numeric solution-manual exercise anchors. Qwen2.5-1.5B plus header suppression reaches audited sample accuracy 1.000, while corpus pypdf exercise-anchor precision/F1 moves from 0.922/0.928 to 0.931/0.929.
- v64 integrated the v63 repair into a real guarded processed root. It suppressed 62 false exercise-header metadata chunks, preserved broad/demo/trap behavior, and improved targeted exercise-header demo readiness from 0.667 to 1.000.
- v65 promoted `axiom/data/processed_exercise_anchor_guard_v0` to the default web runtime path and verified that the app default, launch-script default, and production audit all use the repaired root.
- v66 found a presentation-layer structure bottleneck: raw parser snippets can contain PDF control glyphs and ligatures even when retrieval is correct. A display sanitizer raises presentation-ready and display-noise-free rates from 0.389 to 1.000 while preserving evidence support and unsupported safety.
- v67 found the next product-facing bottleneck: start-of-chunk evidence excerpts can bury the answer even when the selected evidence is correct. Focused evidence windows improve direct first-line rate from 0.000 to 1.000 and snippet expected-marker rate from 0.667 to 1.000 while preserving grounding and refusal metrics.
- v68 found the final query-structure bottleneck in natural user phrasing: generic subspace and eigenvalue questions over-routed to more specialized concepts, direct normal-equations questions could drift toward QR/normal-matrix evidence, and reversed/compact exercise references were not parsed. Reversed/compact section-exercise parsing plus query-signal suppressions recover demo-ready, answerable evidence, top-1 support, answer-term presence, citation clean, and unsupported empty selection to 1.000 on 18 natural/unsupported web rows.
- v69 found a semantic-block structure bottleneck: PDF ligatures make `Deﬁnition` invisible to plain `Definition` matching, and the web path had no direct target for `Definition 159`, `Theorem 7`, `Corollary 389`, or section-qualified examples. Ligature-normalized marker matching plus numeric-boundary checks recover semantic support/top-1/section match from 0.000 to 1.000 while preserving unsupported empty selection 1.000.
- v70 reframed v69 as parser-level automatic registry induction. Raw plain single-parser semantic extraction reaches only 0.600 target coverage because ligatures hide definition markers; ligature normalization raises single-parser coverage to 0.900 but still misses a subsection case. Flat cross-parser consensus also stays at 0.900 because PyMuPDF preserves `2.1.2` while pypdf/Poppler expose only parent `2.1`. Hierarchy-aware cross-parser consensus reconciles that drift and reaches 1.000 target coverage, section match, missing-target rejection, and out-of-scope target presence, while numeric-boundary matching removes 88 substring collisions.
- v71 stress-tested v70 under controlled OCR-like semantic marker corruption. When `Definition`, `Theorem`, `Corollary`, `Lemma`, and `Example` labels are corrupted into confusable forms, raw hierarchy-aware registry induction collapses to 0.000 answerable coverage. A semantic-marker OCR normalizer recovers single-parser coverage to 0.900, and combining it with hierarchy-aware cross-parser consensus restores target coverage, section match, and missing-target rejection to 1.000.
- v72 stress-tested v70/v71 under controlled OCR-like semantic number corruption. When semantic block identifiers such as `159` or `7` are corrupted into forms such as `lSg` or `T`, raw hierarchy-aware registry induction again collapses to 0.000 answerable coverage. Conservative number OCR normalization recovers single-parser coverage to 0.900, and hierarchy-aware cross-parser consensus restores coverage, section match, and missing rejection to 1.000.
- v73 showed that the v72 repair also needs a precision guard. Naive number OCR repair passes answerable coverage, section match, and missing rejection at 1.000, but it creates 40 extra target-section pairs and expands the audited `Theorem 70` candidate count from 2 to 8. A guarded number repair preserves audited coverage while reducing extra target-section pairs to 0, with a remaining global recall trade-off of 14 missing clean pairs.
- v74 integrated guarded OCR-like semantic normalization into the actual web query parser. Exact query parsing only matches 0.167 of answerable OCR-like semantic queries, while the repaired parser reaches 1.000 target match, top-1 semantic support, and top-1 section match. False-target traps and out-of-scope safety still pass at 1.000.
- v75 combines v71 marker damage and v72 number damage. Raw hierarchy-aware registry induction, label-only repair, and number-only repair all remain at 0.000 answerable coverage, proving that the two OCR-like structure channels are separable. Combined guarded repair restores audited coverage, section match, and missing rejection to 1.000 while reducing naive extra target-section pairs from 45 to 4, leaving a measured global recall trade-off of 14 missing clean pairs.
- v76 refines the v75 guard by selectively admitting lower-case `l/g` runs after the stricter prose guard rejects them. This recovers real controlled OCR forms such as `ll`, `lg`, and `gg`, reducing missing clean target-section pairs from 14 to 1 without increasing extra target-section pairs beyond 4. Audited coverage remains 1.000, but the remaining extra/missing pairs keep the limitation explicit.
- v77 shows that the remaining v76 drift is citation/reference contamination rather than OCR-number failure. Adding anchor-context guards with statement-opening cues keeps `Definition 159 Let...` and rejects `illustrates Theorem 261`, `By Theorem 64`, and `example 2x1`-style collisions. Anchor-context clean and OCR-repaired registries both have 561 entries, 526 unique targets, audited metrics 1.000, and 0 extra/missing target-section pairs against each other.
- v78 promotes the anchor-context matcher into the web semantic evidence path. The first regression exposed a production dedupe bug: truncated retrieved chunks could reserve a `chunk_id` before full semantic fallback chunks were scored. Moving dedupe after positive semantic scoring restored v69 semantic-block web metrics and v74 OCR-like query metrics to 1.000, while matcher traps reject references/prose collisions at 1.000.
- v83-v84 moved the system from location lookup toward usable concept QA. General concept questions and broad queries such as rank-nullity, null space, and inner product required chunk-level concepts to be promoted into the runtime query registry.
- v85-v86 showed that free generator comparison is meaningful only after evidence context is fixed. GPT-2, Qwen0.5B, and Qwen1.5B fail differently on the same evidence, while structured answer facts plus multi-evidence citations recover Qwen0.5B and Qwen1.5B to bounded final support 1.000.
- v87-v88 validated that the same scaffold works in the real web path and across multiple free/open-weight models. The remaining lesson is not that every model is equally strong, but that action counts and repair/template rates reveal how much the structure scaffold is doing.
- v89 showed that compact generator rows were still too narrow. A 50-row broad web Local-model audit first dropped final support to 0.650, then recovered to 1.000 only after broad canonical answer facts, explicit query over-target guards, and primary-section multi-citation were added.

## Assignment Alignment

The project should satisfy the final-project bonus criteria with:

- New task/method: automatic mathematical document structure induction for RAG.
- Quantitative evaluation: structure quality, evidence support, final generation support, unsupported refusal, latency.
- Multiple models/datasets: free/open-weight parser or OCR tools, embedding/reranking/generator models, English and Korean/mixed query sets, native-text and OCR-like parse variants.

Paid external API comparisons are optional future work only. They do not directly address the current research bottleneck.

## Next Experiments

### v42 Parser/OCR Structure Benchmark

Status: completed.

Goal: compare parser/OCR structure quality before RAG.

Implemented variants:

- page baseline;
- clean rule parser;
- production graph-section index;
- light/heavy OCR-like corrupted text;
- light/heavy OCR-like corrupted text after normalization.

Metrics:

- section heading recovery;
- exercise boundary recovery;
- source-role preservation;
- formula normalization signals;
- chunk count and average chunk length;
- downstream evidence-package support using the same query set.

Key result:

| Variant | Section anchors | Exercise anchors | Full support |
| --- | ---: | ---: | ---: |
| page_baseline | 0.000 | 0.000 | 0.000 |
| clean | 1.000 | 1.000 | 0.531 |
| production_graph_section | 1.000 | 1.000 | 0.531 |
| ocr_light_raw | 0.000 | 0.000 | 0.000 |
| ocr_light_normalized | 1.000 | 1.000 | 0.531 |
| ocr_heavy_raw | 0.000 | 0.000 | 0.000 |
| ocr_heavy_normalized | 1.000 | 1.000 | 0.531 |

The remaining `0.531` full-support ceiling is now a formula/keyword and automatic-registry problem, not a section/exercise boundary problem.

### v43 Parser-Assisted Registry Induction

Status: completed.

Goal: replace the naive v36 auto registry with structure-aware induction.

Method:

- extract candidate definitions/theorems/examples/exercises from parser output;
- map concept aliases to canonical terms;
- attach section and exercise locations;
- normalize formula variants such as `XDX−1`, `XDX^{-1}`, `A^T A x = A^T b`;
- build concept-to-section and concept-to-evidence registries.

Metrics:

- runtime concept coverage;
- section/exercise routing accuracy;
- evidence-package support;
- gap to manual registry.

Key result:

| Mode | Runtime concept coverage | Evidence support |
| --- | ---: | ---: |
| naive_auto_registry | 0.600 | 0.300 |
| parser_phrase_registry | 0.750 | 0.500 |
| seeded_parser_induced | 1.000 | 0.950 |
| seeded_parser_validated | 1.000 | 1.000 |
| manual_registry_query | 1.000 | 1.000 |

The remaining unsolved problem is not simply recovering locations from parsed text. It is inducing robust query aliases and resolving section ambiguity when multiple sections contain legitimate evidence.

### v44 Real Parser/OCR Adapter

Status: completed.

Goal: move beyond synthetic OCR-like corruption.

Method:

- compare free/local parser adapters: PyMuPDF, pypdf, and Poppler `pdftotext -layout`;
- preserve strict solution-heading parsing as the failure baseline;
- reuse the v42 metrics and downstream eval sets.

Metrics:

- section/exercise boundary recovery;
- formula corruption and recovery;
- source-role preservation;
- downstream evidence support after normalization.

Key result:

| Adapter | Section anchors | Exercise anchors | Exercises | Full support |
| --- | ---: | ---: | ---: | ---: |
| pymupdf strict | 1.000 | 1.000 | 868 | 0.531 |
| pypdf strict | 0.789 | 0.000 | 0 | 0.406 |
| poppler_layout strict | 0.789 | 0.000 | 0 | 0.406 |

The parser adapters preserved text, but `pypdf` and Poppler emitted solution headings inline, e.g. `2.1 Fields`, which the strict solution parser could not use to start exercise chunking.

### v45 Parser-Robust Solution Heading Recovery

Status: completed.

Goal: fix the real parser bottleneck found in v44 without changing the retrieval or generation model.

Method:

- keep v44 strict mode as baseline;
- add an optional inline solution-heading detector to `build_solution_exercise_chunks`;
- rerun the same parser adapters and eval sets with `--solution-heading-mode inline`.

Key result:

| Adapter | Section anchors | Exercise anchors | Exercises | Full support |
| --- | ---: | ---: | ---: | ---: |
| pymupdf inline | 1.000 | 1.000 | 868 | 0.531 |
| pypdf inline | 1.000 | 1.000 | 810 | 0.531 |
| poppler_layout inline | 1.000 | 1.000 | 808 | 0.531 |

This closes the parser-layout gap for the current corpus. The remaining bottleneck is no longer section/exercise recovery; it is alias induction, formula/keyword normalization, and ambiguous section disambiguation.

### v46 Real Parser Registry Stress

Status: completed.

Goal: determine what bottleneck remains after v45 parser-heading recovery.

Method:

- build temporary processed corpora from PyMuPDF, pypdf, and Poppler outputs;
- evaluate strict and inline heading modes;
- compare blind, naive auto registry, parser phrase registry, seeded parser registry, and localized registry query modes;
- run both English fresh and Korean/mixed eval sets with unsupported traps.

Key result:

| Condition | Evidence support | English | Korean/mixed | Unsupported empty |
| --- | ---: | ---: | ---: | ---: |
| parser phrase registry, recovered parser | 0.438 | 0.500 | 0.333 | 1.000 |
| seeded parser validated, recovered parser | 0.875 | 1.000 | 0.667 | 1.000 |
| localized registry query, strict pypdf/Poppler | 0.812 | 0.800 | 0.833 | 1.000 |
| localized registry query, recovered parser | 1.000 | 1.000 | 1.000 | 1.000 |

Conclusion:

- v45's parser-heading recovery is necessary because strict pypdf/Poppler output caps even the localized upper bound at `0.812`.
- Once parser structure is recovered, the next bottleneck is bilingual alias induction and localized query-to-concept mapping.

### v47 Automatic Localized Alias Induction

Status: completed.

Goal: reduce dependence on audited localized query aliases.

Method:

- run deterministic seeded parser validation first;
- when deterministic parsing has no localized concept, use free local Qwen 0.5B/1.5B models to propose candidate concepts from query text;
- convert candidate concepts into parser-derived section/role metadata;
- let the evidence selector validate candidates against recovered parser structure.

Metrics:

- runtime concept coverage on Korean/mixed queries;
- evidence support gap to `localized_registry_query`;
- unsupported empty selection;
- alias false-positive rate on unsupported traps.

Key result:

| Mode | Evidence support | Unsupported empty |
| --- | ---: | ---: |
| seeded parser validated | 0.667 | 1.000 |
| model-only Qwen 0.5B | 0.750 | 1.000 |
| model-only Qwen 1.5B | 0.833 | 1.000 |
| seeded + single-model fallback | 0.917 | 1.000 |
| seeded + two-model union fallback | 1.000 | 1.000 |

Conclusion:

- Local models are useful as bounded alias proposers, not as replacements for structure rules.
- The two models have complementary failure modes, so candidate union plus parser-validated evidence selection closes the current Korean/mixed alias gap.
- The next stress test should use a fresh localized holdout or the web QA surface, because v47 is still evaluated on the existing curated Korean/mixed set.

### v48 Free Model Matrix

Status: completed as a fresh localized alias holdout.

Goal: stress-test the v47 alias router and satisfy the multiple-model criterion without paid APIs.

Implemented scope:

- created a new Korean/mixed localized holdout with 20 answerable rows and 4 unsupported traps;
- compared Qwen 0.5B/1.5B alias mappers, localized lexical rules, query-signal guards, and hybrid union modes;
- added context-aware disambiguation for formula and Korean wording signals.

Metrics:

- evidence support;
- unsupported refusal;
- average mapper latency.

Key result:

| Mode | Evidence support | Unsupported empty |
| --- | ---: | ---: |
| seeded parser validated | 0.200 | 1.000 |
| localized registry query | 0.400 | 1.000 |
| query signal guard | 0.750 | 1.000 |
| Qwen 1.5B model-only | 0.750 | 1.000 |
| seeded + two-model union fallback | 0.750 | 1.000 |
| query-signal + two-model union + disambiguation | 1.000 | 1.000 |

Conclusion:

- Fresh localized generalization was not solved by the v47 model union alone.
- The winning pattern is model recall plus query-signal precision plus parser-validated evidence selection.
- The next remaining product-facing step is to integrate or evaluate this router in the web QA path.

### v49 Web QA Evaluation

Status: completed.

Goal: evaluate the user-facing system, not only offline scripts.

Method:

- wire the v48 alias router into the Gradio web path as `v48_query_signal_model_alias_union`;
- evaluate the Evidence-only web path on the v48 fresh localized answerable and unsupported sets;
- compare legacy web evidence selection against guarded web evidence selection.

Metrics:

- answerable evidence support;
- unsupported empty selection;
- unsupported false evidence;
- citation cleanliness;
- latency.

Key result:

| Condition | Mode | Evidence support | Unsupported empty | Unsupported false evidence |
| --- | --- | ---: | ---: | ---: |
| legacy | v48 query-signal + model union | 1.000 | 0.000 | 1.000 |
| guarded | v48 query-signal + model union | 1.000 | 1.000 | 0.000 |

Conclusion:

- Offline unsupported metrics do not automatically prove web safety, because the web app does not know `answerable=false`.
- The production web path needs out-of-scope and no-target gates before evidence selection.
- The guarded v48 router is now the strongest user-facing configuration.

### v51 Automatic Layout Structure Benchmark

Status: completed.

Goal: measure automatic document-structure induction before downstream RAG scoring.

Method:

- compare PyMuPDF, pypdf, and Poppler line extraction;
- evaluate strict split-line section detection against inline heading recovery and lightweight normalization;
- use production graph-section chunks as silver structure labels;
- measure corpus-level section/exercise precision, recall, and F1;
- measure eval-anchor recall and formula-target recall over English, Korean/mixed, and fresh localized query sets.

Key result:

| Adapter | Mode | Section F1 | Exercise F1 | Eval section recall | Eval exercise recall | Formula target recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PyMuPDF | strict | 0.876 | 0.977 | 1.000 | 1.000 | 0.333 |
| pypdf | strict | 0.084 | 0.041 | 0.059 | 0.000 | 0.333 |
| pypdf | inline | 0.919 | 0.949 | 1.000 | 1.000 | 0.333 |
| pypdf | normalized inline | 0.919 | 0.929 | 1.000 | 1.000 | 0.556 |
| Poppler | strict | 0.039 | 0.000 | 0.059 | 0.000 | 0.333 |
| Poppler | inline | 0.944 | 0.966 | 1.000 | 1.000 | 0.333 |

Conclusion:

- The parser-heading bottleneck is not just a downstream retrieval artifact; it appears directly in line/block structure detection.
- Inline heading recovery fixes pypdf and Poppler section/exercise anchors.
- Formula target recall remains weak, so the next useful experiment is formula/OCR normalization rather than another parser or API comparison.

### v52 Formula/OCR Normalization

Status: completed.

Goal: measure whether mathematical formula targets are missing because the content is absent, or because parser text represents notation differently from user queries.

Method:

- compare PyMuPDF, pypdf, and Poppler output;
- evaluate `literal`, `ocr_basic`, and `formula_alias` normalization;
- target formula notation drift such as `A^T A` vs `AT A`, `R^T R` vs `RT R`, `lambda` vs `λ`, `Sigma` vs `Σ`, and `m_A(A)=0` vs `mA(A)=0`;
- measure global target recall, expected-section target recall, and row all-formula rate.

Key result:

| Adapter | Mode | Global target recall | Section target recall | Row all-formula rate |
| --- | --- | ---: | ---: | ---: |
| PyMuPDF | literal | 0.333 | 0.231 | 0.261 |
| PyMuPDF | formula alias | 1.000 | 1.000 | 1.000 |
| pypdf | literal | 0.333 | 0.231 | 0.261 |
| pypdf | OCR basic | 0.556 | 0.231 | 0.261 |
| pypdf | formula alias | 1.000 | 1.000 | 1.000 |
| Poppler | literal | 0.333 | 0.231 | 0.261 |
| Poppler | formula alias | 1.000 | 1.000 | 1.000 |

Conclusion:

- The remaining v51 bottleneck was formula notation drift, not missing textbook content.
- Generic OCR cleanup is too weak for mathematical RAG because it does not know that `AT` may mean `A^T`, or `λ` may answer a query written as `lambda`.
- Formula-aware aliases recover the current target set across all free parsers, but they must be guarded: naive compact matching can confuse `XDX` with ordinary text such as `ex dx`.
- This motivated v53, which integrated formula-aware normalization into retrieval and web evidence selection.

### v53 Formula-Aware Evidence Path Integration

Status: completed and integrated into the web evidence selector.

Goal: test whether formula normalization improves real selected evidence, not only offline target matching.

Method:

- compare current guarded web evidence selection against formula-only and current+formula reranking;
- evaluate formula-bearing rows from English fresh, Korean/mixed, and fresh localized sets;
- add unsupported formula distractors to test safety;
- measure package support, top-1 support, formula target coverage, and unsupported false evidence.

Key result:

| Condition | Evidence support | Top-1 support | Formula all-target | Top-1 formula | Unsupported empty | Unsupported false evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| current guarded | 1.000 | 0.931 | 1.000 | 0.793 | 1.000 | 0.000 |
| formula only, unguarded | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| formula only, guarded | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| current + formula alias | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |

Conclusion:

- Formula-aware fallback/reranking fixes top-1 evidence errors on formula-heavy rows.
- Formula matching alone is too permissive; out-of-scope formula distractors must be blocked by the web safety gate.
- The current production candidate is guarded query routing plus formula-aware evidence reranking.

### v54 Broad Web Top-1 Audit

Status: completed and integrated into the web evidence selector.

Goal: test whether the guarded formula-aware web path stays top-1 grounded and safe beyond formula-specific examples.

Method:

- combine v30 English fresh, v37 Korean/mixed, and v48 fresh localized rows;
- compare guarded web selection with and without formula-aware reranking;
- inspect top-1 failures and unsupported false-evidence rows;
- repair structure routing only where the failure has a concrete parser/query cause.

Initial bottlenecks:

- projection, Gram-Schmidt, spectral theorem, QR, subspace, determinant, and linear-independence queries acquired overly broad concept sets;
- unsupported traps with Transformer attention, AdamW/Solar, grade/homework, and quantum teleportation still received evidence if they included a real linear-algebra keyword;
- explicit invalid section/exercise targets were not checked against the index before fallback selection.

Key result after repair:

| Condition | Evidence support | Top-1 support | Top-1 section | Unsupported empty | Unsupported false evidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| guarded no formula | 1.000 | 0.942 | 0.942 | 1.000 | 0.000 |
| guarded formula | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |

Conclusion:

- Formula-aware web reranking is now validated on a broader web audit, not only a formula-specific subset.
- The important contribution is the error-driven repair loop: each top-1 or unsupported failure was mapped to a structure signal and then retested quantitatively.

### v55 Web User Audit

Status: completed.

Goal: validate the final web path on a compact set of demo-style user questions.

Method:

- use 18 representative web questions across textbook concepts, solution-manual lookups, formula notation, Korean aliases, unsupported traps, and invalid section targets;
- require supported selected evidence, supported top-1 evidence, clean citations, and expected answer terms for answerable rows;
- require no selected evidence and `Citations: none` for unsupported rows;
- report cold-start and warm latency separately.

Key result:

| Metric | Value |
| --- | ---: |
| Demo-ready rate | 1.000 |
| Answerable top-1 support | 1.000 |
| Unsupported empty selection | 1.000 |
| Citation clean | 1.000 |
| Cold-start latency | 21.39 sec |
| Warm average latency | 0.51 sec |

Conclusion:

- The system now has a reproducible demo question set tied to measured behavior.
- Remaining work for submission is packaging: record the mp4, build slides, and optionally add manual review notes over the v55 rows.

### v56 Browser UI End-To-End Audit

Status: completed.

Goal: validate the actual browser-visible Gradio path rather than only the backend `answer_question()` path.

Key result:

| Metric | Value |
| --- | ---: |
| UI OK rate | 1.000 |
| Failed IDs | [] |
| Avg latency sec | 8.73 |
| Max latency sec | 23.36 |

Conclusion:

- The web runtime patch (`queue=False` on the Ask button event) fixed the Gradio queue lock issue seen during demo recording.
- The demo path now validates server startup, textbox input, button click, rendered answer/evidence/status, and unsupported refusal.

### v57 Caption/Table Structure Contamination Benchmark

Status: completed.

Goal: quantify automatic structure contamination where figure/table/caption text becomes section metadata.

Key result:

| Strategy | Fig/table content | Metadata suspicious | Safe caption metadata | Duplicate IDs |
| --- | ---: | ---: | ---: | ---: |
| page | 0.635 | 0.000 | 1.000 | 0.000 |
| fixed | 0.048 | 0.000 | 1.000 | 0.000 |
| section | 0.119 | 0.032 | 0.797 | 0.024 |
| solution | 0.367 | 0.057 | 0.881 | 0.313 |
| graph_section | 0.367 | 0.057 | 0.881 | 0.313 |

Conclusion:

- Caption/table content should remain available as evidence; removing it would lose useful textbook information.
- The repair target is narrower: suppress low-trust section labels/titles when they look like axes, captions, prose sentences, table values, or caption-number conflicts.
- This is a concrete Document AI issue that remains after the web demo succeeds.

### v58 Guarded Metadata Suppression

Status: completed.

Goal: repair v57-style contamination without deleting raw text and without regressing the existing web path.

Key result:

| Suite | Root | Evidence support | Top-1 support | Demo-ready | Unsupported empty | Expected refusal |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| broad web | baseline | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| broad web | guarded | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| demo web | baseline | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| demo web | guarded | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| contamination traps | baseline | 0.000 | 0.000 | 0.000 | 0.333 | 0.000 |
| contamination traps | guarded | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 |

Conclusion:

- The guard suppresses low-trust section/exercise metadata while preserving raw chunk text.
- `section`, `solution`, and `graph_section` suspicious metadata counts drop to 0 in the guarded processed root.
- Broad/demo web rows remain stable; contaminated explicit targets now refuse instead of selecting false evidence.

### v59 Production Guarded Web Default

Status: completed.

Goal: promote the v58 guarded root from an experiment artifact to the default web runtime path.

Key result:

| Suite | Root | Evidence support | Top-1 support | Demo-ready | Unsupported empty | Expected refusal |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| broad web | production_default | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| demo web | production_default | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| contamination traps | production_default | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 |

Conclusion:

- `axiom.web_app.DEFAULT_PROCESSED_ROOT` and `axiom/scripts/run_web_app.sh` now default to `axiom/data/processed_caption_table_guard_v0`.
- The caption/table repair is now part of the normal app path.
- Future automatic-structure experiments should build on the guarded root as the current baseline.

### v60 Local Model Structure Induction

Status: completed.

Goal: test whether free local models can propose parser-line structure labels without becoming final judges.

Key result:

| Model | Model acc | Guarded acc | Model macro F1 | Guarded macro F1 | Structural recall | False structural on irrelevant | Guarded false structural |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 0.500 | 0.643 | 0.432 | 0.594 | 0.583 | 1.000 | 0.000 |
| Qwen2.5-1.5B | 0.589 | 0.714 | 0.536 | 0.699 | 0.667 | 0.875 | 0.000 |

Conclusion:

- Small local models are useful as candidate proposers, but not as direct structure labelers.
- Parser/rule guards make candidate acceptance safe by removing false structural labels on irrelevant lines.
- The next bottleneck is recall: single-line prompts miss some structure labels, and v61 shows that raw context windows are not the right repair. The next candidate is distilled parser features rather than more raw neighboring text.

### v61 Context-Window Structure Proposal

Status: completed.

Goal: test whether nearby parser lines improve the v60 single-line structure-label recall bottleneck.

Key result:

| Model | Prompt | Guarded acc | Guarded macro F1 | Structural recall | Guarded false structural |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | single line | 0.679 | 0.618 | 0.625 | 0.000 |
| Qwen2.5-0.5B | context window | 0.357 | 0.301 | 0.250 | 0.000 |
| Qwen2.5-1.5B | single line | 0.732 | 0.704 | 0.688 | 0.000 |
| Qwen2.5-1.5B | context window | 0.589 | 0.603 | 0.521 | 0.000 |

Conclusion:

- Naive raw context windows are harmful.
- The models likely overreact to neighboring line types or label the wrong line.
- The next repair should distill parser context into compact features instead of raw nearby text.

### v62 Distilled Parser-Feature Structure Proposal

Status: completed.

Goal: test whether compact parser-derived features repair the v61 raw-context failure.

Key result:

| Model | Prompt | Guarded acc | Guarded macro F1 | Structural recall | Guarded false structural |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | single line | 0.679 | 0.618 | 0.625 | 0.000 |
| Qwen2.5-0.5B | feature hints | 0.375 | 0.331 | 0.271 | 0.000 |
| Qwen2.5-1.5B | single line | 0.732 | 0.704 | 0.688 | 0.000 |
| Qwen2.5-1.5B | feature hints | 0.857 | 0.810 | 0.833 | 0.000 |

Conclusion:

- Distilled parser features help only once the local model is strong enough to follow the feature schema.
- Qwen2.5-1.5B recovered 7 structural failures and created 0 new structural failures versus single-line prompting.
- Qwen2.5-0.5B should not be used for feature-heavy structure labeling.
- The next bottleneck is exercise-anchor recovery, especially bare-number solution-manual rows.

### v63 Exercise-Anchor Repair

Status: completed.

Goal: repair the remaining v62 exercise-anchor failures without accepting every numeric solution-manual line as an exercise.

Key result:

| Model/policy | Label audit | Accuracy | Macro F1 | Structural recall | Exercise precision | Exercise recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B v62 feature hints | audited | 0.857 | 0.801 | 0.833 | 0.000 | 0.000 |
| Qwen2.5-1.5B naive override | audited | 0.982 | 0.982 | 0.979 | 0.875 | 1.000 |
| Qwen2.5-1.5B header suppression | audited | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Corpus-level result:

| Adapter | Naive P/R/F1 | Header-suppression P/R/F1 | Strict P/R/F1 |
| --- | --- | --- | --- |
| pypdf | 0.922/0.935/0.928 | 0.931/0.928/0.929 | 0.932/0.913/0.923 |
| Poppler | 0.982/0.948/0.964 | 0.988/0.941/0.964 | 0.989/0.939/0.963 |

Conclusion:

- Header suppression is the best current repair candidate.
- Naive numeric override creates misleading legacy scores by accepting section/page headers as exercises.
- Strict repair loses recall on true exercises split as bare `N.` lines.
- The next step is to apply header suppression to a guarded processed-root variant and rerun web audits.

### v64 Exercise-Anchor Guarded Root

Status: completed.

Goal: apply v63 header suppression to the actual guarded processed corpus and verify web behavior.

Method:

- build `axiom/data/processed_exercise_anchor_guard_v0` from `axiom/data/processed_caption_table_guard_v0`;
- suppress only false exercise-header metadata while preserving raw text and raw metadata fields;
- rerun broad web, demo web, contamination-trap, and targeted exercise-header audits.

Key result:

| Suite | Caption/table guarded | Exercise-anchor guarded |
| --- | ---: | ---: |
| Broad web demo-ready | 1.000 | 1.000 |
| Demo web demo-ready | 1.000 | 1.000 |
| Contamination-trap demo-ready | 1.000 | 1.000 |
| Exercise-header demo-ready | 0.667 | 1.000 |
| Selected suppressed chunks in exercise-header cases | 4 | 0 |

Transform result:

- transformed chunks: 6850;
- suppressed false exercise-header chunks: 62;
- affected strategies: `solution` 42, `graph_section` 20.

Conclusion:

- The v63 repair transfers from parser-line diagnosis to the actual retrieval corpus.
- The repair removes false section/page-header exercise anchors without breaking previously validated web behavior.

### v65 Production Exercise-Anchor Default

Status: completed.

Goal: make the v64 repaired root the real web-app default, not only an experiment artifact.

Key result:

| Contract check | Passed |
| --- | ---: |
| `web_app.DEFAULT_PROCESSED_ROOT` matches repaired root | true |
| `scripts/run_web_app.sh` default matches repaired root | true |
| production experiment root matches repaired root | true |

Production audit:

| Suite | Evidence support | Top-1 support | Demo-ready | Unsupported empty | Expected refusal |
| --- | ---: | ---: | ---: | ---: | ---: |
| broad web | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| demo web | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| contamination traps | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 |

Conclusion:

- The current best runtime root is now `axiom/data/processed_exercise_anchor_guard_v0`.
- The latest production path includes both caption/table metadata suppression and exercise-header anchor suppression.

### v66 Web Presentation Audit

Status: completed.

Goal: verify that final web answers are not only grounded, but also clean enough to show in a demo.

Method:

- run the v55 demo-style questions against the v65 production root;
- compare raw parser display text against the production sanitized display text;
- count PDF control glyphs, replacement characters, ligatures, citation-line placement, answer length, evidence support, and unsupported refusal.

Key result:

| Metric | Raw display | Sanitized display |
| --- | ---: | ---: |
| Presentation-ready | 0.389 | 1.000 |
| Display-noise-free | 0.389 | 1.000 |
| Answerable evidence support | 1.000 | 1.000 |
| Answerable top-1 support | 1.000 | 1.000 |
| Unsupported empty selection | 1.000 | 1.000 |

Conclusion:

- PDF display artifacts are a real user-facing bottleneck even after retrieval and citation metrics pass.
- The repair should stay display-only: clean visible snippets while preserving raw evidence and metadata for search/audit.
- This improves the demo artifact without claiming a broader OCR solution than the system actually implements.

### v67 Focused Direct Answer Audit

Status: completed.

Goal: make the final web answer more directly useful while preserving retrieval and safety behavior.

Method:

- keep the v65 production root, v48 query router, selected evidence, and safety gates fixed;
- compare the legacy start-of-chunk answer against a focused answer format;
- require the first line to contain the expected answer term and stay short;
- require the evidence snippet to contain an expected concept, keyword, or answer marker.

Key result:

| Metric | Legacy start-snippet | Focused answer |
| --- | ---: | ---: |
| Direct first-line rate | 0.000 | 1.000 |
| Snippet expected-marker rate | 0.667 | 1.000 |
| Avg first-line length | 602.7 | 42.5 |
| Demo-ready | 1.000 | 1.000 |
| Evidence support | 1.000 | 1.000 |
| Unsupported empty selection | 1.000 | 1.000 |

Conclusion:

- Correct retrieval is not the same as a good answer surface.
- The final answer should state the short answer first, then cite a local evidence window centered on the relevant marker.
- This is a user-facing repair, not a change to the retrieval or verifier claims.

### v68 Natural Web Query Robustness Audit

Status: completed.

Goal: test whether the final web path handles natural user wording rather than only curated demo prompts.

Method:

- create 18 natural/unsupported web rows;
- include generic concept questions, direct definition questions, formula/application questions, reversed exercise wording, compact `4.6 #2` notation, invalid exercise targets, and unsupported traps;
- manually probe failure cases before the final run, then patch query structure induction rather than changing the answer model.

Initial bottlenecks:

- generic subspace questions were suppressed by specialized orthogonal-complement/projection routing;
- eigenvalue/eigenvector questions could drift toward characteristic-polynomial or spectral-theorem evidence;
- normal-equations questions could over-route to QR or normal-matrix evidence;
- `exercise 2 in section 4.6` and `4.6 #2` were not recognized as explicit solution-manual targets.

Key result after repair:

| Metric | Value |
| --- | ---: |
| Demo-ready | 1.000 |
| Answerable evidence support | 1.000 |
| Answerable top-1 support | 1.000 |
| Answer term present | 1.000 |
| Unsupported empty selection | 1.000 |
| Citation clean | 1.000 |

Conclusion:

- Natural language query structure is part of document structure for a RAG system: the system must recover whether a user is asking for a generic concept, a specialized concept, or a section/exercise target.
- v68 closes the current final-web robustness gap without changing the retrieved corpus or generation model.

### v69 Semantic Block Web Audit

Status: completed.

Goal: add semantic block targets to the structure layer so the user can ask for definitions, theorems, corollaries, lemmas, and examples by number.

Method:

- detect `Definition/Theorem/Corollary/Lemma/Example + number` in the user query;
- normalize PDF ligatures such as `Deﬁnition` before matching evidence text;
- require numeric boundaries so `Theorem 7` does not match `Theorem 70`;
- support section-qualified targets such as `Example 8 in Section 2.3`;
- compare the previous path, simulated by removing semantic block metadata, against the repaired semantic path.

Key result:

| Condition | Demo-ready | Semantic support | Top-1 semantic | Top-1 section | Unsupported empty |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline without semantic block | 0.071 | 0.000 | 0.000 | 0.000 | 1.000 |
| semantic block guarded | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Conclusion:

- Section/exercise metadata is not enough for mathematical textbook QA.
- The system also needs semantic block targets, because users naturally ask for numbered definitions/theorems/examples.
- This repair is structure-layer work, not model scaling.

### v70 Cross-Parser Semantic Registry Induction

Status: completed.

Goal: convert v69's semantic block repair into an automatic parser-level registry rather than only a web-time fallback.

Method:

- extract definition/theorem/corollary/lemma/example markers from PyMuPDF, pypdf, and Poppler parser-derived chunks;
- compare raw plain matching, ligature-normalized single-parser matching, any-parser union, flat parser consensus, and hierarchy-aware parser consensus;
- evaluate against the v69 semantic target set;
- audit substring collisions removed by numeric-boundary matching.

Key result:

| Condition | Answerable coverage | Section match | Missing rejection | Avg confidence | Failed IDs |
| --- | ---: | ---: | ---: | ---: | --- |
| raw plain single parser | 0.600 | 0.600 | 1.000 | 1.00 | 5 |
| normalized single parser | 0.900 | 0.900 | 1.000 | 1.00 | 1 |
| flat cross-parser consensus 2+ | 0.900 | 0.900 | 1.000 | 3.00 | 1 |
| hierarchical cross-parser consensus 2+ | 1.000 | 1.000 | 1.000 | 3.00 | 0 |

Additional finding:

- naive substring matching produced 102 target hits, but only 14 survived numeric-boundary matching; 88 were collisions such as `Theorem 2` inside later theorem numbers or `Theorem 7` inside `Theorem 70`.

Conclusion:

- Automatic structure induction needs parser-agreement confidence, Unicode/ligature normalization, numeric-boundary checks, and section hierarchy reconciliation.
- This strengthens the project claim: the bottleneck is not only finding relevant text, but building a trustworthy structure registry from noisy parser output.

### v71 Semantic Marker OCR Robustness

Status: completed.

Goal: test whether the v70 automatic semantic registry survives OCR-like corruption of the semantic markers themselves.

Method:

- reuse the v70 semantic-block target set and parser outputs;
- corrupt semantic marker labels into controlled OCR-confusable forms such as `Def1 ni tion`, `The0 rem`, `Coro11ary`, `Lem ma`, and `Examp1e`;
- repair those marker forms with a small semantic-marker OCR normalizer before registry induction;
- compare clean hierarchy-aware consensus, corrupted raw hierarchy-aware consensus, repaired single-parser induction, and repaired hierarchy-aware consensus.

Key result:

| Condition | Answerable coverage | Section match | Missing rejection | Failed IDs |
| --- | ---: | ---: | ---: | --- |
| clean hierarchical consensus 2+ | 1.000 | 1.000 | 1.000 | [] |
| OCR-corrupted raw hierarchical consensus 2+ | 0.000 | 0.000 | 1.000 | 11 |
| OCR-repaired single parser | 0.900 | 0.900 | 1.000 | 1 |
| OCR-repaired hierarchical consensus 2+ | 1.000 | 1.000 | 1.000 | [] |

Conclusion:

- The semantic registry can fail completely when the structural marker token is damaged, even if the surrounding document text still exists.
- Marker OCR normalization is necessary, but not sufficient alone: repaired single-parser extraction still misses the v70 subsection drift case.
- The best current automatic structure recipe is marker OCR normalization plus hierarchy-aware cross-parser consensus.
- This is a controlled OCR-like benchmark, not a claim that full scanned mathematical OCR is solved.

### v72 Semantic Number OCR Robustness

Status: completed.

Goal: test whether the v70/v71 automatic semantic registry survives OCR-like corruption of the semantic block identifier.

Method:

- reuse the v69/v70/v71 semantic-block target set and parser outputs;
- corrupt marker numbers such as `159`, `7`, and `389` into OCR-confusable forms such as `lSg`, `T`, and `E8g`;
- repair those numbers with a conservative OCR-number normalizer before registry induction;
- compare clean hierarchy-aware consensus, corrupted raw hierarchy-aware consensus, repaired single-parser induction, and repaired hierarchy-aware consensus.

Key result:

| Condition | Answerable coverage | Section match | Missing rejection | Failed IDs |
| --- | ---: | ---: | ---: | --- |
| clean hierarchical consensus 2+ | 1.000 | 1.000 | 1.000 | [] |
| number OCR-corrupted raw hierarchical consensus 2+ | 0.000 | 0.000 | 1.000 | 11 |
| number OCR-repaired single parser | 0.900 | 0.900 | 1.000 | 1 |
| number OCR-repaired hierarchical consensus 2+ | 1.000 | 1.000 | 1.000 | [] |

Conclusion:

- Semantic block numbers are structure-bearing identifiers; treating them as ordinary text makes the registry brittle.
- Number OCR normalization repairs controlled digit-confusion damage, but does not solve parser section drift by itself.
- The current semantic registry recipe is label normalization, number normalization, numeric-boundary checking, and hierarchy-aware parser consensus.

### v73 Semantic Number OCR Precision Guard

Status: completed.

Goal: test whether v72's number OCR repair creates hidden precision errors even when target-level evaluation passes.

Method:

- reuse the v72 corrupted-number chunks;
- compare naive number OCR repair with a guarded repair that rejects prose-like lowercase tokens after semantic labels;
- evaluate answerable target coverage and compare target-section pair expansion against the clean registry.

Key result:

| Condition | Answerable coverage | Section match | Missing rejection | Unique targets |
| --- | ---: | ---: | ---: | ---: |
| clean hierarchical consensus 2+ | 1.000 | 1.000 | 1.000 | 544 |
| naive number OCR repair | 1.000 | 1.000 | 1.000 | 551 |
| guarded number OCR repair | 1.000 | 1.000 | 1.000 | 534 |

Precision audit:

| Metric | Naive repair | Guarded repair |
| --- | ---: | ---: |
| Extra target-section pairs | 40 | 0 |
| Candidate count for `Theorem 70` row | 8 | 2 |
| Missing clean target-section pairs | 1 | 14 |

Conclusion:

- Target-level coverage alone is too coarse for automatic structure induction.
- OCR-number repair must report precision drift, candidate expansion, and missing-pair trade-offs.
- The best current recipe is guarded identifier normalization plus hierarchy-aware parser consensus, with a documented global recall trade-off.

### v74 Web Query-Side Semantic OCR Normalization

Status: completed.

Goal: move the OCR-like semantic normalization lesson from parser-output registries into the user-facing web query parser.

Method:

- add guarded OCR-like semantic label and number normalization to `web_app.py`;
- compare the old exact parser against the repaired parser on OCR-like semantic user questions;
- verify semantic fallback evidence, prose-like false-target traps, and out-of-scope safety.

Key result:

| Metric | Value |
| --- | ---: |
| Baseline answerable target match | 0.167 |
| Repaired answerable target match | 1.000 |
| Repaired top-1 semantic support | 1.000 |
| Repaired top-1 section match | 1.000 |
| False-target trap rejection | 1.000 |
| Out-of-scope refusal | 1.000 |

Conclusion:

- OCR-like corruption can appear in the query, not only in parser output.
- Guarded query normalization makes copied noisy semantic targets usable in the final web app.
- Safety still dominates retrieval: an out-of-scope question is refused even if its semantic target can be recovered.

### v75 Combined Semantic OCR Robustness

Status: completed.

Goal: test whether semantic marker repair and semantic number repair are individually sufficient when both channels are corrupted together.

Method:

- combine controlled marker-label corruption from v71 with controlled number corruption from v72;
- compare raw hierarchy-aware consensus, label-only repair, number-only repair, combined naive repair, and combined guarded repair;
- evaluate answerable coverage/section/missing-target metrics plus precision drift against the clean registry.

Key result:

| Condition | Answerable coverage | Section match | Missing rejection | Unique targets |
| --- | ---: | ---: | ---: | ---: |
| clean hierarchical consensus 2+ | 1.000 | 1.000 | 1.000 | 544 |
| combined OCR-corrupted raw consensus | 0.000 | 0.000 | 1.000 | 0 |
| label-only repair | 0.000 | 0.000 | 1.000 | 4 |
| number-only repair | 0.000 | 0.000 | 1.000 | 0 |
| combined naive repair | 1.000 | 1.000 | 1.000 | 551 |
| combined guarded repair | 1.000 | 1.000 | 1.000 | 534 |

Precision audit:

| Metric | Naive repair | Guarded repair |
| --- | ---: | ---: |
| Extra target-section pairs | 45 | 4 |
| Missing clean target-section pairs | 1 | 14 |
| Candidate expansion rows | 1 | 1 |

Conclusion:

- Label OCR repair and number OCR repair are both necessary when semantic markers are copied from noisy parser/OCR text.
- Target-level success alone is still insufficient; the guarded repair preserves audited task success but must report remaining extra pairs and missing clean pairs.
- The final automatic-structure story is now a measured decomposition: label normalization, identifier normalization, hierarchy reconciliation, and precision guards.

### v76 Selective Semantic OCR Guard

Status: completed.

Goal: improve v75's guarded recall without reopening prose-like false positives.

Method:

- reuse the v75 combined marker+number corruption setup;
- compare the v75 guarded baseline with a selective lowercase guard;
- allow lower-case rejected number candidates only when they consist solely of `l/g`, the controlled OCR confusions for digits `1/9`;
- audit answerable metrics plus extra and missing target-section pairs.

Key result:

| Repair | Targets | Extra target-section pairs | Missing clean pairs | Candidate expansion rows |
| --- | ---: | ---: | ---: | ---: |
| v75 guarded baseline | 534 | 4 | 14 | 1 |
| v76 selective lowercase 1/9 guard | 543 | 4 | 1 | 1 |

Conclusion:

- A very narrow OCR-number exception can recover most guarded-repair recall loss.
- The exception does not increase measured extra target-section pairs in this corpus because it only admits `l/g` lower-case runs after strict guard rejection.
- The remaining extra 4 and missing 1 pairs are the next automatic-structure limitation.

### v77 Semantic Anchor-Context Guard

Status: completed.

Goal: distinguish true semantic block starts from citations and prose collisions.

Method:

- use v76 selective OCR repair as the starting point;
- add strict suffix boundaries so `example 2x1` is not read as `Example 2`;
- accept marker occurrences with statement-opening cues such as `Let`, `Suppose`, and `If`;
- reject reference contexts such as `illustrates Theorem 261`, `By Theorem 64`, and parenthetical citations.

Key result:

| Registry | Entries | Unique targets | Answerable coverage | Section match | Missing rejection |
| --- | ---: | ---: | ---: | ---: | ---: |
| old clean consensus | 746 | 544 | 1.000 | 1.000 | 1.000 |
| v76 selective OCR | 749 | 543 | 1.000 | 1.000 | 1.000 |
| anchor-context clean | 561 | 526 | 1.000 | 1.000 | 1.000 |
| anchor-context selective OCR | 561 | 526 | 1.000 | 1.000 | 1.000 |

Pair drift:

| Audit | Extra pairs | Missing pairs |
| --- | ---: | ---: |
| old clean vs v76 selective | 4 | 1 |
| anchor clean vs anchor selective OCR | 0 | 0 |

Conclusion:

- A semantic marker hit is not automatically a semantic block anchor.
- Anchor-context guards remove citation/reference contamination while preserving the audited semantic target task.
- This gives the strongest automatic-structure result so far: label repair, number repair, hierarchy reconciliation, selective guards, and anchor-context validation all work together.

### v78 Web Semantic Anchor-Context Regression

Status: completed.

Goal: promote v77 anchor-context matching into the actual web semantic evidence path.

Method:

- patch `web_app.py` so `semantic_block_matches_text()` requires anchor-context validation;
- rerun v69 semantic-block web audit and v74 OCR-like semantic query audit;
- add matcher-level valid-anchor and reference/prose trap rows;
- fix the exposed fallback dedupe bug by adding semantic candidates to `seen` only after positive semantic scoring.

Key result:

| Metric | Value |
| --- | ---: |
| v69 semantic demo-ready | 1.000 |
| v69 semantic support | 1.000 |
| v69 top-1 section | 1.000 |
| v74 repaired target match | 1.000 |
| v74 repaired top-1 support | 1.000 |
| valid anchor match | 1.000 |
| reference/prose trap rejection | 1.000 |

Conclusion:

- Anchor-context validation is now part of the web evidence path, not only an offline registry audit.
- The regression found and fixed a real production bug in semantic fallback deduplication.
- This strengthens the final story because an offline structure insight became a web-path behavior improvement.

## Implementation Priority

1. Keep the web UI usable for manual inspection.
2. Treat parser-robust heading recovery as part of the production structure layer.
3. Treat the v48 query-signal plus model-union alias router as the current production candidate.
4. Use the guarded web path as the demo target before spending more effort on generation models.
5. Use `axiom/docs/next_auto_structure_experiments.md` as the post-v49 roadmap.
6. Keep guarded formula-aware evidence reranking enabled in the web app.
7. Use v54 as the broad top-1 audit baseline before adding larger model or OCR experiments.
8. Use v55 as the demo-readiness audit baseline for the final mp4 and slides.
9. Use v56 as the browser-visible UI validation baseline.
10. Use v57 as the caption/table metadata-contamination baseline.
11. Use v58 as the guarded metadata suppression regression baseline.
12. Use v59 as the production guarded web-default baseline.
13. Use v60 as the local small-model structure-labeling stress baseline.
14. Use v61 as the negative raw-context-window baseline.
15. Use v62 as the best model-assisted structure-proposal baseline for Qwen2.5-1.5B with feature hints.
16. Use v63 as the exercise-anchor repair baseline.
17. Use v64/v65 as the current production-root integration baseline.
18. Use v66 as the final web presentation-quality audit.
19. Use v67 as the final direct-answer/focused-snippet audit.
20. Use v68 as the final natural-query robustness audit.
21. Use v69 as the semantic block target audit.
22. Use v70 as the parser-level semantic registry induction audit with hierarchy-aware cross-parser consensus.
23. Use v71 as the semantic-marker OCR robustness audit for automatic semantic registries.
24. Use v72 as the semantic-number OCR robustness audit for automatic semantic registries.
25. Use v73 as the precision-guard audit for OCR-number repair.
26. Use v74 as the web query-side OCR-like semantic target normalization audit.
27. Use v75 as the combined semantic OCR robustness audit for automatic semantic registries.
28. Use v76 as the selective OCR guard refinement that improves v75's precision-recall trade-off.
29. Use v77 as the semantic anchor-context guard audit for citation/reference contamination.
30. Use v78 as the production web regression for semantic anchor-context matching and fallback dedupe repair.
31. Use v79 as the broad natural-query web regression after anchor-context web integration.
32. Use v80 as the unified OCR-like structure-surface audit across section/exercise, formula, semantic registry, and final web-path evidence.
33. Use v81 as the small macOS Vision real-OCR feasibility probe over rendered textbook/solution pages.
34. Use v82 as the final structure-confidence audit: suspicious metadata is removed, but section suppression and solution exercise-anchor gaps remain visible and should be framed as confidence/risk routing issues.
35. Use v83 as the general concept QA usability audit: ordinary English/Korean questions now get explanatory first lines plus grounded evidence, not only location-style evidence retrieval.
36. Use v84 as the broad concept bridge audit: chunk-level concept metadata already contains many concepts that query-signal-only misses, so the runtime query layer must promote those concepts into structured targets.
37. v85/v85b is now complete; use it as the free/open-weight generator comparison on the fixed v84 structure-aware retrieval path. The diagnostic `selected_k=1` run shows that top-1 chunk evidence is too narrow for some general concept questions; the `selected_k=3` rerun fixes evidence support and leaves a clear generator-quality split.
38. v86 is now complete; use it as the structured generation scaffold audit showing that answer facts and concept-supporting multi-citations recover the remaining Qwen1.5B failures and lift both Qwen0.5B and Qwen1.5B scaffolded final support to 1.000.
39. Next target: integrate the v86 scaffold into the web local-model answer path and audit the browser-visible behavior. Keep v81 as an appendix-style feasibility probe unless the project scope is explicitly reopened for a scanned-OCR benchmark.
