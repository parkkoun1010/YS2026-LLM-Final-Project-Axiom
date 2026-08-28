# Next Automatic Structure Experiments

Updated: 2026-06-21

## Decision

Do not spend the remaining project time on paid API-to-API comparisons. The stronger research direction is:

> Can a free/local pipeline induce OCR-like document structure from mathematical PDFs well enough to make small-model RAG reliable?

This keeps the work aligned with the assignment bonus criteria while making the project more defensible for an Upstage-style Document AI / Solar post-training conversation.

## Why This Is The Right Next Direction

- The current system already shows that manually or semi-manually recovered structure can make retrieval and web safety strong.
- The unsolved part is automatic structure induction: turning raw parser/OCR output into section, exercise, source-role, concept, formula, and multilingual alias signals.
- v36, v42, v43, v44, v45, v46, v47, v48, v49, v54, v68-v88 already isolate this bottleneck quantitatively across parser structure, OCR-like structure signals, general concept QA, scaffolded generation, and web-path model comparison.
- Paid API comparison would answer a weaker question: which hosted model/parser is better today. The project question is stronger: what structure must a system recover, and how can a local/free pipeline recover it?

## Latest Completed Extension

Status: completed through v89.

- v83-v84 moved the app beyond location lookup into general linear-algebra concept QA and broad concept routing.
- v85-v86 compared free/open-weight generators after fixing evidence context, then added structured answer facts and multi-evidence citations to repair small-model generation failures.
- v87 validated the scaffold in the actual `Local model` web path and repaired query-concept canonicalization failures for rank-nullity, Gram-Schmidt, and Korean basis queries.
- v88 compared GPT-2, Qwen2.5-0.5B, and Qwen2.5-1.5B through that same web path. All pass the bounded final metrics, but action counts show different scaffold dependence.
- v89 broadened the web `Local model` audit to 50 rows from v68, v83, and v84. The first run exposed final support 0.650 due to missing broad canonical facts, query over-targeting, and citation-section aggregation; the final repaired run reaches evidence/final/refusal/citation 1.000.

Next useful work, if time remains, is not a paid API race. The strongest additions would be a refreshed browser/demo recording after the v89 web-path repairs, a larger manually reviewed user-query set, or a larger structure-confidence benchmark over more parser/OCR pages.

## Server Note

If a heavier OCR/model experiment is needed, use the GPU server provided by the user:

```bash
ssh -p 32642 root@165.132.46.90
```

Use the server for local open-weight models, OCR engines, embedding/reranking baselines, or batch evaluation. Do not use paid external APIs unless the scope is explicitly reopened.

## v51: Automatic Layout Structure Benchmark

Research question:

> Can free parsers automatically recover layout blocks that match the current structured chunks?

Status: completed locally.

Planned inputs:

- textbook PDF;
- solution manual PDF;
- parser outputs from PyMuPDF, pypdf, and Poppler;
- optional bounding-box/layout extraction when available.

Core structure labels:

- source role: textbook vs solution manual;
- chapter/section heading;
- exercise number;
- definition/theorem/example/proof marker;
- formula-bearing line;
- table-like line;
- page number.

Metrics:

- section-heading F1;
- exercise-boundary F1;
- source-role accuracy;
- formula-line recall;
- table-like block recall;
- downstream evidence support using the same v48/v49 query sets.

Expected value:

- This turns "PDF structuring matters" into a direct document-understanding benchmark, not just a retrieval benchmark.
- It gives a concrete failure map for OCR-like structure recovery.

Result:

| Adapter | Mode | Section F1 | Exercise F1 | Formula target recall |
| --- | --- | ---: | ---: | ---: |
| PyMuPDF | strict | 0.876 | 0.977 | 0.333 |
| pypdf | strict | 0.084 | 0.041 | 0.333 |
| pypdf | inline | 0.919 | 0.949 | 0.333 |
| pypdf | normalized inline | 0.919 | 0.929 | 0.556 |
| Poppler | strict | 0.039 | 0.000 | 0.333 |
| Poppler | inline | 0.944 | 0.966 | 0.333 |

Interpretation:

- The v44/v45 parser-heading bottleneck is confirmed at line/block level.
- Inline heading detection repairs pypdf/Poppler section and exercise structure.
- Formula target recall remained low, which motivated the completed v52 formula/OCR normalization experiment.

## v52: OCR-Like Noise And Formula Normalization

Research question:

> Which mathematical structure signals break first under OCR-like corruption?

Status: completed locally.

Method:

- compare PyMuPDF, pypdf, and Poppler parser output;
- evaluate three text normalization modes: `literal`, `ocr_basic`, and `formula_alias`;
- use English fresh, Korean/mixed, and fresh localized eval rows;
- measure global formula target recall, expected-section formula target recall, and row all-formula rate;
- inspect first-hit lines to catch false positives.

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

Interpretation:

- Basic OCR normalization alone is not enough.
- Formula-aware aliases recover all current formula targets in their expected sections across all three free parsers.
- The experiment found a real false-positive risk: naive matching can treat `ex dx` as `XDX`. v52 therefore uses target-specific guarded matching for compact formulas.

## v53: Formula-Aware Evidence Path Integration

Research question:

> Does formula-aware structure recovery improve actual retrieval/web evidence selection, not just offline formula matching?

Status: completed locally and integrated into `axiom.web_app`.

Method:

- compare current guarded web evidence selection against formula-only and current+formula reranking;
- include formula-bearing rows from English fresh, Korean/mixed, and fresh localized eval sets;
- add unsupported formula distractors for Jordan form, Fourier/Parseval, and Markov chains;
- measure package-level support, top-1 support, selected formula-target coverage, and unsupported false evidence.

Key result:

| Condition | Evidence support | Top-1 support | Formula all-target | Top-1 formula | Unsupported empty | Unsupported false evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| current guarded | 1.000 | 0.931 | 1.000 | 0.793 | 1.000 | 0.000 |
| formula only, unguarded | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |
| formula only, guarded | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| current + formula alias | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |

Interpretation:

- v52's formula alias recovery does improve the actual web evidence path.
- Formula-only retrieval is unsafe because out-of-scope formula distractors receive false evidence unless the web safety gate is active.
- The production pattern should be guarded structure-aware routing plus formula-aware fallback/reranking.
- v53 also exposed a disambiguation repair: `XDX^{-1}` suppresses SVD, while SVD/Sigma/unitary/singular-value questions suppress diagonalization.

## v54: Broad Web Top-1 Audit

Research question:

> Does the guarded formula-aware web path remain top-1 grounded and safe beyond formula-specific rows?

Status: completed locally and integrated into `axiom.web_app`.

Method:

- combine v30 English fresh, v37 Korean/mixed, and v48 fresh localized answerable/unsupported rows;
- compare guarded web selection without formula reranking against the current guarded formula-aware web default;
- measure package support, top-1 support, top-1 location match, unsupported empty selection, unsupported false evidence, and latency;
- inspect failed rows to repair structure routing rather than only reporting aggregate scores.

Initial bottlenecks:

- over-broad concept routing around projection, Gram-Schmidt, spectral theorem, QR, subspace, determinant, and linear independence;
- unsupported traps combining valid math words with out-of-domain requests such as Transformer attention, AdamW/Solar, grades/homework, and quantum teleportation;
- invalid explicit targets such as `Section 12.5 Exercise 99`;
- formula reranking could promote noisy formula evidence when the query did not actually need formula structure.

Key result after repair:

| Condition | Evidence support | Top-1 support | Top-1 section | Unsupported empty | Unsupported false evidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| guarded no formula | 1.000 | 0.942 | 0.942 | 1.000 | 0.000 |
| guarded formula | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |

Interpretation:

- The current web default is now stronger than the v53 formula subset result: it is top-1 grounded across the broader audited web surface.
- The remaining no-formula misses show why formula-aware evidence remains useful, while the safety repairs show why it must stay guarded.

## v55: Web User Audit And Demo Readiness

Research question:

> Is the final guarded web path ready to show in a short user-facing demo across answerable, solution-manual, formula, Korean/English, invalid-target, and unsupported queries?

Status: completed locally.

Method:

- create a compact demo-style audit set with 18 representative web questions;
- include 12 answerable rows and 6 unsupported rows;
- require answerable rows to have supported selected evidence, supported top-1 evidence, clean citation syntax, and the expected answer term;
- require unsupported rows to select no evidence and end with `Citations: none`;
- report cold-start and warm latency separately.

Key result:

| Metric | Value |
| --- | ---: |
| Demo-ready rate | 1.000 |
| Answerable demo-ready | 1.000 |
| Unsupported demo-ready | 1.000 |
| Answerable top-1 support | 1.000 |
| Unsupported empty selection | 1.000 |
| Citation clean | 1.000 |
| Cold-start latency | 21.39 sec |
| Warm average latency | 0.51 sec |

Interpretation:

- The current web app has a reproducible demo question set rather than only cherry-picked examples.
- The cold-start latency should be acknowledged in the demo/report; warmed interaction is fast enough for a live walkthrough.

## v56: Browser UI End-To-End Audit

Research question:

> Does the actual browser-visible Gradio path work end to end after the demo-runtime patch?

Status: completed locally.

Result:

| Metric | Value |
| --- | ---: |
| UI OK rate | 1.000 |
| Failed IDs | [] |
| Avg latency | 8.73 sec |
| Max latency | 23.36 sec |

Interpretation:

- v55 validated the backend answer function; v56 validates server startup, browser input, Ask button behavior, rendered answer/evidence/status, and refusal.
- This closes the gap between offline metrics and demo reliability.

## v57: Caption/Table Structure Contamination Benchmark

Research question:

> Where does the current automatic structure layer still confuse figure/table/caption text with section metadata?

Status: completed locally.

Method:

- audit `page`, `fixed`, `section`, `solution`, and `graph_section` chunks;
- flag figure/table/caption content separately from actual metadata contamination;
- detect axis-like section titles, caption-number conflicts, prose/caption titles, numeric table values used as section labels, and duplicate contaminated chunk IDs.

Result:

| Strategy | Fig/table content | Metadata suspicious | Safe caption metadata | Duplicate IDs |
| --- | ---: | ---: | ---: | ---: |
| page | 565/890 (0.635) | 0/890 (0.000) | 565/565 (1.000) | 0/890 (0.000) |
| fixed | 109/2256 (0.048) | 0/2256 (0.000) | 109/109 (1.000) | 0/2256 (0.000) |
| section | 64/538 (0.119) | 17/538 (0.032) | 51/64 (0.797) | 13/538 (0.024) |
| solution | 581/1583 (0.367) | 91/1583 (0.057) | 512/581 (0.881) | 495/1583 (0.313) |
| graph_section | 581/1583 (0.367) | 91/1583 (0.057) | 512/581 (0.881) | 495/1583 (0.313) |

Representative failures:

- `section_label=2.5`, `section_title=x`: figure-axis/caption text became section metadata.
- `section_label=1.9156`: a solution-manual numeric table value became a section label.
- `section_title=FIGURE 2.7`: caption text was promoted to a heading.

Interpretation:

- Figure/table/caption content is common and useful; it should remain searchable evidence.
- The metadata contamination is smaller but real; the production repair should suppress low-trust section label/title metadata before exact-target routing, concept routing, and citation display.

## v58: Guarded Metadata Suppression

Research question:

> Can we suppress caption/table-contaminated section metadata without deleting useful evidence or breaking the existing web QA path?

Status: completed locally.

Method:

- create `axiom/data/processed_caption_table_guard_v0`;
- preserve raw chunk text;
- store suppressed values in `section_label_raw`, `section_title_raw`, and `exercise_label_raw`;
- clear searchable/citable `section_label`, `section_title`, and `exercise_label` on suspicious chunks;
- repair duplicate chunk IDs with stable guarded suffixes;
- compare baseline vs guarded on broad web rows, demo rows, and explicit contamination traps.

Result:

| Suite | Root | Evidence support | Top-1 support | Demo-ready | Unsupported empty | Expected refusal |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| broad web | baseline | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| broad web | guarded | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| demo web | baseline | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| demo web | guarded | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| contamination traps | baseline | 0.000 | 0.000 | 0.000 | 0.333 | 0.000 |
| contamination traps | guarded | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 |

Interpretation:

- The v57 bottleneck can be repaired as metadata suppression rather than content deletion.
- Existing broad/demo behavior does not regress.
- Explicit contaminated targets such as `Section 1.9156 Exercise 6` are now refused as invalid targets instead of receiving false evidence.

## v59: Production Guarded Web Default

Research question:

> Is the v58 guarded structure repair actually used by the default web runtime path?

Status: completed locally.

Method:

- set `axiom.web_app.DEFAULT_PROCESSED_ROOT` to `axiom/data/processed_caption_table_guard_v0`;
- set `axiom/scripts/run_web_app.sh` default `PROCESSED_ROOT` to the same guarded root;
- rerun broad web, demo web, and contamination trap rows on the production default path.

Result:

| Suite | Root | Evidence support | Top-1 support | Demo-ready | Unsupported empty | Expected refusal |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| broad web | production_default | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| demo web | production_default | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| contamination traps | production_default | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 |

Interpretation:

- The guarded root is now the normal web-app path, not only an experimental variant.
- The v57/v58 repair loop is closed at the product/demo layer.
- The next work should move back to automatic structure induction, not paid API comparison.

## v60: Free Local Model Structure Induction

Research question:

> Can small/free local models propose useful structure labels without being trusted as final judges?

Status: completed locally.

Models:

- `Qwen/Qwen2.5-0.5B-Instruct`;
- `Qwen/Qwen2.5-1.5B-Instruct`.

Method:

- sample balanced pypdf and Poppler `normalized_inline` parser lines;
- silver-label lines as heading, exercise, theorem, example, proof, formula, or irrelevant;
- ask each local model to produce one JSON label;
- compare model-only labels against guarded labels that are accepted only when parser/rule evidence supports them.

Result:

| Model | Model acc | Guarded acc | Model macro F1 | Guarded macro F1 | Structural recall | False structural on irrelevant | Guarded false structural |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | 0.500 | 0.643 | 0.432 | 0.594 | 0.583 | 1.000 | 0.000 |
| Qwen2.5-1.5B | 0.589 | 0.714 | 0.536 | 0.699 | 0.667 | 0.875 | 0.000 |

Interpretation:

- Model-only structure labeling is not reliable enough; both models over-label irrelevant lines as structural.
- Guarding eliminates false structural labels on irrelevant lines, but does not fix structural recall.
- The next bottleneck is recall-oriented candidate generation with more parser context, not blind model trust.

## v61: Context-Window Structure Proposal

Research question:

> Can parser context windows help small local models recover structure labels that single-line prompts miss?

Status: completed locally.

Method:

1. Use the same balanced pypdf/Poppler parser-line samples as v60.
2. Compare a single-line prompt against a raw context-window prompt with the previous two and next two parser lines.
3. Re-run Qwen2.5-0.5B/1.5B structure labeling.
4. Keep parser/rule validator as an acceptance gate.

Result:

| Model | Prompt | Guarded acc | Guarded macro F1 | Structural recall | Guarded false structural |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | single line | 0.679 | 0.618 | 0.625 | 0.000 |
| Qwen2.5-0.5B | context window | 0.357 | 0.301 | 0.250 | 0.000 |
| Qwen2.5-1.5B | single line | 0.732 | 0.704 | 0.688 | 0.000 |
| Qwen2.5-1.5B | context window | 0.589 | 0.603 | 0.521 | 0.000 |

Interpretation:

- Raw neighboring lines make the models worse, not better.
- The model appears to overreact to nearby structure or label the wrong line.
- Guarding still prevents false structural labels on irrelevant lines, but it cannot recover recall if the model picks the wrong structural label.
- The next experiment should use distilled parser features instead of raw neighboring text.

## v62: Distilled Parser-Feature Structure Proposal

Research question:

> Can structured parser features improve recall where raw context windows failed?

Status: completed locally.

Method:

1. Start from the same v60/v61 balanced samples.
2. Replace raw neighboring text with compact features:
   - current line starts with section pattern;
   - current line starts with solution-manual exercise number;
   - formula signal;
   - theorem/example/proof prefix;
   - current section state;
   - previous/next line type only, not full text.
3. Re-run Qwen2.5-0.5B/1.5B.
4. Keep parser/rule validator as the acceptance gate.

Result:

| Model | Prompt | Guarded acc | Guarded macro F1 | Structural recall | Guarded false structural |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B | single line | 0.679 | 0.618 | 0.625 | 0.000 |
| Qwen2.5-0.5B | context window | 0.357 | 0.301 | 0.250 | 0.000 |
| Qwen2.5-0.5B | feature hints | 0.375 | 0.331 | 0.271 | 0.000 |
| Qwen2.5-1.5B | single line | 0.732 | 0.704 | 0.688 | 0.000 |
| Qwen2.5-1.5B | context window | 0.589 | 0.603 | 0.521 | 0.000 |
| Qwen2.5-1.5B | feature hints | 0.857 | 0.810 | 0.833 | 0.000 |

Interpretation:

- Distilled parser features repair the v61 raw-context failure for Qwen2.5-1.5B, but not for Qwen2.5-0.5B.
- The 1.5B feature-hint condition recovers 7 structural failures and creates 0 new structural failures versus single-line prompting.
- The 0.5B condition still degrades, so feature-heavy structure labeling has a minimum model-capacity requirement.
- The remaining 1.5B feature-hint failures are exercise-anchor rows, making bare-number solution exercise recovery the next bottleneck.

Expected value:

- v61 showed that raw context is harmful.
- v62 shows that distilled parser context gives the useful signal without distraction only when the local model is strong enough to follow the feature schema.

## v63: Exercise-Anchor Repair

Research question:

> Can the structure layer repair the remaining v62 exercise-anchor failures without blindly trusting every numeric solution line?

Status: completed locally.

Method:

1. Start from v62 `feature_hints` predictions.
2. Compare original guarded model output, naive numeric exercise override, header-suppression repair, and stricter conservative repair.
3. Add an audited label pass that treats trailing-dot section/page headers like `3.10. GRAPH THEORY 85` as headings, not exercises.
4. Run a corpus-level exercise-anchor audit over pypdf and Poppler parser lines.

Result:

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

Interpretation:

- Header suppression is the current best repair: it removes section/page header false positives while avoiding most of the recall loss from stricter filtering.
- Naive exercise override gives misleading legacy scores because it accepts a mislabeled section/page header.
- Strict repair is too conservative because parser line breaks can split real exercise starts into bare `N.` lines.

## v64: Integrate Exercise-Anchor Repair Into Guarded Root

Research question:

> Does header-suppression exercise repair preserve broad/demo/trap web behavior after being applied to the actual processed root?

Status: completed locally.

Method:

1. Create a repaired processed-root variant that applies v63 header suppression to solution-manual exercise metadata.
2. Preserve raw text and raw metadata fields for auditability.
3. Rerun broad web, demo web, and contamination-trap audits.
4. Compare against v59 production guarded default.

Result:

| Check | Baseline guarded root | Exercise-anchor guarded root |
| --- | ---: | ---: |
| Broad web demo-ready | 1.000 | 1.000 |
| Demo web demo-ready | 1.000 | 1.000 |
| Contamination-trap demo-ready | 1.000 | 1.000 |
| Exercise-header case demo-ready | 0.667 | 1.000 |
| Selected suppressed chunks in exercise-header cases | 4 | 0 |

Transform summary:

- source root: `axiom/data/processed_caption_table_guard_v0`;
- target root: `axiom/data/processed_exercise_anchor_guard_v0`;
- transformed chunks: 6850;
- suppressed false exercise-header metadata chunks: 62;
- suppressed strategies: `solution` 42, `graph_section` 20.

Interpretation:

- The v63 repair is not just a parser-line sample improvement; it removes false exercise anchors from the actual processed corpus.
- The repair does not regress broad/demo web behavior or previous contamination-trap safety.
- Targeted exercise-header cases now avoid selecting suppressed header chunks.

Expected value:

- This closes the loop from parser-line diagnosis to production-like web behavior.
- It checks whether the local structure repair is actually useful to user-facing retrieval rather than just sample scoring.

## v65: Production Exercise-Anchor Web Default

Research question:

> Is the v64 exercise-anchor guarded root now the actual default used by the web app and launch script?

Status: completed locally.

Method:

1. Set `axiom.web_app.DEFAULT_PROCESSED_ROOT` to `axiom/data/processed_exercise_anchor_guard_v0`.
2. Set `axiom/scripts/run_web_app.sh` default `PROCESSED_ROOT` to the same root.
3. Run the production default contract check plus broad/demo/trap web audits.

Result:

| Check | Passed |
| --- | ---: |
| Web app default matches exercise-anchor guarded root | true |
| Launch-script default matches exercise-anchor guarded root | true |
| Experiment root matches exercise-anchor guarded root | true |
| Broad web production-default audit | true |
| Demo web production-default audit | true |
| Contamination-trap production-default audit | true |

Interpretation:

- The final demo/runtime path now uses the stronger guarded root, not the older caption/table-only guarded root.
- v58-v59 and v63-v65 form two structure-repair loops: first caption/table metadata contamination, then false exercise-header anchors.

## v66: Web Presentation Audit And Display Sanitizer

Research question:

> Are final web answers visually clean enough for a demo after the production root is fixed?

Status: completed locally.

Method:

1. Reuse the v55 demo-style web questions.
2. Keep the v65 production root and evidence selector fixed.
3. Compare raw parser display text against sanitized production display text.
4. Count control glyphs, ligatures, citation-line placement, answer length, evidence support, and unsupported refusal.

Result:

| Metric | Raw display | Sanitized display |
| --- | ---: | ---: |
| Presentation-ready | 0.389 | 1.000 |
| Display-noise-free | 0.389 | 1.000 |
| Answerable evidence support | 1.000 | 1.000 |
| Answerable top-1 support | 1.000 | 1.000 |
| Unsupported empty selection | 1.000 | 1.000 |

Interpretation:

- The next bottleneck after evidence correctness was display quality.
- PDF parser control glyphs can leak into formula/matrix snippets without affecting support metrics.
- A display-only sanitizer fixes the demo surface while preserving raw evidence for audit.

## v67: Focused Direct Answer Audit

Research question:

> Can the web answer state the answer directly and show the relevant evidence window instead of the beginning of a long chunk?

Status: completed locally.

Method:

1. Reuse the v55 demo-style questions and v65 production root.
2. Keep selected evidence and safety gates fixed.
3. Compare the legacy start-of-chunk answer format against the focused answer format.
4. Measure direct first-line rate, snippet expected-marker rate, demo readiness, evidence support, and unsupported refusal.

Result:

| Metric | Legacy start-snippet | Focused answer |
| --- | ---: | ---: |
| Direct first-line rate | 0.000 | 1.000 |
| Snippet expected-marker rate | 0.667 | 1.000 |
| Avg first-line length | 602.7 | 42.5 |
| Demo-ready | 1.000 | 1.000 |
| Evidence support | 1.000 | 1.000 |
| Unsupported empty selection | 1.000 | 1.000 |

Interpretation:

- Correct evidence selection still needs answer-surface design.
- Focused evidence windows make the output easier to inspect in a demo without claiming any new retrieval score.

## v68: Natural Web Query Robustness Audit

Research question:

> Does the final guarded app survive natural user phrasing, compact exercise references, and unsupported traps beyond the curated demo questions?

Status: completed locally.

Method:

1. Probe the final web selector with natural questions before creating the audit.
2. Fix query-structure failures in section/exercise parsing and concept suppression.
3. Evaluate 18 natural/unsupported rows covering concept, definition, formula, application, reversed exercise wording, compact `4.6 #2`, invalid exercise targets, and unsupported traps.

Initial bottlenecks:

- `subspace` and `eigenvalue/eigenvector` questions could be over-specialized into nearby but wrong concepts.
- `normal equations` could drift toward QR/normal-matrix evidence.
- `exercise 2 in section 4.6` and `4.6 #2` were not recognized as explicit solution-manual targets.

Result:

| Metric | Value |
| --- | ---: |
| Demo-ready | 1.000 |
| Answerable evidence support | 1.000 |
| Answerable top-1 support | 1.000 |
| Answer term present | 1.000 |
| Unsupported empty selection | 1.000 |
| Citation clean | 1.000 |

Interpretation:

- The final web app now has a natural-query audit in addition to the curated demo audit.
- The repair is still structure-centric: recover the user's intended concept or explicit section/exercise target before retrieval, then keep the same guarded evidence selector.

## v69: Semantic Block Web Audit

Research question:

> Can the final guarded app answer numbered semantic block queries such as `Definition 159`, `Theorem 7`, `Corollary 389`, and `Example 8 in Section 2.3`?

Status: completed locally.

Method:

1. Probe semantic block queries against the existing web path.
2. Add ligature-normalized semantic marker matching and numeric-boundary checks.
3. Compare a baseline path without semantic block metadata against the repaired semantic-block guarded path.

Initial bottlenecks:

- The PDF contains many `Deﬁnition/deﬁnition` ligatures but no plain `Definition`, so direct marker matching misses definitions.
- The previous web path could map `Definition 159` to unrelated characteristic-polynomial evidence.
- `Theorem 7`/`Corollary 389` had no structured target and were refused.
- Naive semantic matching could match `Theorem 7` inside `Theorem 70`.

Result:

| Condition | Demo-ready | Semantic support | Top-1 semantic | Top-1 section | Unsupported empty |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline without semantic block | 0.071 | 0.000 | 0.000 | 0.000 | 1.000 |
| semantic block guarded | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Interpretation:

- Semantic block targeting is a useful next structure layer beyond section/exercise metadata.
- The repair keeps unsupported safety intact while adding direct support for definitions, theorems, corollaries, lemmas, and examples.

## v70: Cross-Parser Semantic Registry Induction

Research question:

> Can semantic block structure be induced as a parser-level registry, not only repaired at web-query time?

Status: completed locally.

Method:

- build semantic block registries from PyMuPDF, pypdf, and Poppler parser-derived chunks;
- compare raw plain single-parser extraction, ligature-normalized single-parser extraction, parser union, flat cross-parser consensus, and hierarchy-aware cross-parser consensus;
- evaluate against the v69 semantic block target set;
- separately audit numeric-boundary collisions where substring matching confuses `Theorem 7` with `Theorem 70` or `Theorem 2` with `Theorem 20+`.

Metrics:

- answerable semantic target coverage;
- answerable section match;
- missing semantic-block rejection;
- out-of-scope target presence;
- adapter confidence;
- substring collision hits removed by numeric-boundary matching.

Result:

| Condition | Entries | Unique targets | Answerable coverage | Section match | Missing rejection | Avg confidence | Failed IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| raw plain single parser | 584 | 428 | 0.600 | 0.600 | 1.000 | 1.00 | 5 |
| normalized single parser | 710 | 544 | 0.900 | 0.900 | 1.000 | 1.00 | 1 |
| normalized union any parser | 789 | 544 | 1.000 | 1.000 | 1.000 | 2.80 | 0 |
| flat cross-parser consensus 2+ | 706 | 541 | 0.900 | 0.900 | 1.000 | 3.00 | 1 |
| hierarchical cross-parser consensus 2+ | 746 | 544 | 1.000 | 1.000 | 1.000 | 3.00 | 0 |

Numeric-boundary audit:

| Target | Substring hits | Boundary hits | Collision hits |
| --- | ---: | ---: | ---: |
| definition:1 | 27 | 3 | 24 |
| definition:6 | 4 | 2 | 2 |
| example:8 | 4 | 1 | 3 |
| theorem:2 | 55 | 1 | 54 |
| theorem:7 | 6 | 1 | 5 |

Interpretation:

- v69's web-time semantic repair is now backed by a parser-level automatic registry experiment.
- Ligature normalization is necessary but not sufficient: even normalized single-parser extraction misses a subsection case.
- Flat parser consensus is too strict when parsers disagree at section granularity.
- Hierarchy-aware consensus is the better automatic structure primitive because it reconciles `2.1.2` vs parent `2.1` without accepting missing semantic blocks.
- Numeric-boundary matching is not cosmetic; it removes 88 false substring collisions on the v69 target surface.

## v71: Semantic Marker OCR Robustness

Status: completed.

Research question:

> Does the v70 semantic registry still work when OCR-like noise corrupts the semantic markers themselves?

Method:

- start from the v70 cross-parser semantic registry setup;
- corrupt `Definition`, `Theorem`, `Corollary`, `Lemma`, and `Example` markers into OCR-confusable forms such as `Def1 ni tion`, `The0 rem`, `Coro11ary`, `Lem ma`, and `Examp1e`;
- compare corrupted raw registry induction, repaired single-parser induction, and repaired hierarchy-aware cross-parser consensus;
- keep the same semantic-block target eval set used by v69/v70.

Key result:

| Condition | Answerable coverage | Section match | Missing rejection | Failed IDs |
| --- | ---: | ---: | ---: | --- |
| clean hierarchical consensus 2+ | 1.000 | 1.000 | 1.000 | [] |
| OCR-corrupted raw hierarchical consensus 2+ | 0.000 | 0.000 | 1.000 | 11 |
| OCR-repaired single parser | 0.900 | 0.900 | 1.000 | 1 |
| OCR-repaired hierarchical consensus 2+ | 1.000 | 1.000 | 1.000 | [] |

Interpretation:

- Semantic registry induction can fail before retrieval even begins if OCR-like noise hides the labels that define the structure.
- A small semantic-marker OCR normalizer is enough for this controlled marker-noise case, but single-parser repair still inherits the v70 subsection drift failure.
- The robust automatic-structure primitive is therefore marker normalization plus hierarchy-aware parser consensus.
- This is not a full scanned-PDF OCR claim; it isolates one reportable bottleneck in OCR-like semantic marker damage.

## v72: Semantic Number OCR Robustness

Status: completed.

Research question:

> Does the semantic registry still work when the semantic block number is OCR-corrupted, even if the label word remains visible?

Method:

- start from the same v70/v71 semantic-block registry setup;
- corrupt semantic identifiers such as `159`, `7`, and `389` into OCR-confusable forms such as `lSg`, `T`, and `E8g`;
- compare raw digit-only registry induction against conservative number OCR normalization;
- preserve the hierarchy-aware cross-parser consensus evaluation.

Key result:

| Condition | Answerable coverage | Section match | Missing rejection | Failed IDs |
| --- | ---: | ---: | ---: | --- |
| clean hierarchical consensus 2+ | 1.000 | 1.000 | 1.000 | [] |
| number OCR-corrupted raw hierarchical consensus 2+ | 0.000 | 0.000 | 1.000 | 11 |
| number OCR-repaired single parser | 0.900 | 0.900 | 1.000 | 1 |
| number OCR-repaired hierarchical consensus 2+ | 1.000 | 1.000 | 1.000 | [] |

Interpretation:

- Semantic block identifiers are structure signals, not ordinary text.
- Digit-only matching is brittle under OCR-like confusions such as `1/l/I`, `5/S`, `7/T`, and `9/g`.
- Conservative number normalization repairs the controlled numeric-damage case, but single-parser extraction still keeps the v70 subsection drift gap.
- The current recipe is label normalization, number normalization, and hierarchy-aware parser consensus.

## v73: Semantic Number OCR Precision Guard

Status: completed.

Research question:

> Does number OCR repair introduce false positives even when answerable coverage looks perfect?

Method:

- reuse the v72 corrupted-number setup;
- compare naive number OCR repair against a guarded repair that rejects prose-like lowercase tokens after semantic labels;
- measure not only eval target coverage but also registry expansion against the clean semantic registry.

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

Interpretation:

- A perfect target-coverage score can hide registry precision drift.
- Naive number repair over-generates targets by reading prose-like tokens as numeric identifiers.
- Guarded repair removes the extra target-section pairs while preserving the audited semantic-block target coverage.
- The remaining trade-off is global registry recall: guarded repair misses 14 clean target-section pairs outside the audited target set.

## v74: Web Query-Side Semantic OCR Normalization

Status: completed.

Research question:

> Does OCR-like semantic normalization help real user queries, not only parser-output registries?

Method:

- add guarded OCR-like label and number normalization to `web_app.py`'s semantic target extractor;
- test OCR-like user queries such as `Def1 ni tion lSg`, `The0 rem T`, `Coro11ary E8g`, `Lem ma EE`, and `Examp1e B in Section 2.3`;
- compare the old exact parser with the repaired parser;
- verify semantic evidence fallback, false-target traps, and out-of-scope safety.

Key result:

| Metric | Value |
| --- | ---: |
| Baseline answerable target match | 0.167 |
| Repaired answerable target match | 1.000 |
| Repaired top-1 semantic support | 1.000 |
| Repaired top-1 section match | 1.000 |
| False-target trap rejection | 1.000 |
| Out-of-scope refusal | 1.000 |

Interpretation:

- Parser-side OCR repair is not enough; user queries can also contain copied OCR-like corruption.
- Guarded query-side normalization lets the web app recover semantic targets without treating prose such as `theorem to` as `Theorem 70`.
- Web safety still has priority: an out-of-scope Transformer query is refused even if it contains a recoverable semantic target.

## v75: Combined Semantic OCR Robustness

Research question:

> If semantic labels and numbers are both OCR-corrupted, can a single repair channel recover the automatic registry?

Status: completed.

Method:

- combine the v71 marker-label corruption and v72 number corruption in the parser chunks;
- compare raw hierarchy-aware consensus, label-only repair, number-only repair, combined naive repair, and combined guarded repair;
- audit target coverage together with extra target-section pairs and missing clean pairs.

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

Interpretation:

- Label repair and number repair are separate channels; each alone fails when both structure-bearing tokens are damaged.
- Combined guarded repair restores the audited semantic-block task, but still exposes a precision-recall trade-off.
- This is a stronger final bottleneck than a pure success metric: automatic structure repair must report coverage, precision drift, and missing clean structure together.

## v76: Selective Semantic OCR Guard

Research question:

> Can we recover v75's guarded-repair recall loss without reopening the prose-like false-positive problem?

Status: completed.

Method:

- start from the v75 combined semantic OCR corruption setup;
- keep the strict v73/v75 guard for prose-like lower-case tokens;
- after that guard rejects a token, allow only lower-case `l/g` runs because they are the controlled OCR outputs of `1/9`;
- compare the v75 guarded baseline with the selective lowercase guard on missing clean pairs and extra target-section pairs.

Key result:

| Repair | Targets | Extra target-section pairs | Missing clean pairs | Candidate expansion rows |
| --- | ---: | ---: | ---: | ---: |
| v75 guarded baseline | 534 | 4 | 14 | 1 |
| v76 selective lowercase 1/9 guard | 543 | 4 | 1 | 1 |

Interpretation:

- v75's recall loss mostly came from real OCR number forms such as `ll`, `lg`, and `gg`.
- Selectively admitting only `l/g` lower-case runs improves global registry recall without increasing measured extra pairs.
- The remaining extra 4 and missing 1 pairs preserve the honest limitation: this is a better guard, not a general OCR solution.

## v77: Semantic Anchor-Context Guard

Research question:

> Are remaining semantic registry errors caused by OCR-number repair, or by treating citations as block starts?

Status: completed.

Method:

- compare the v76 selective registry against the old clean registry;
- build an anchor-context clean registry that requires strict suffix boundaries plus statement-opening cues such as `Let`, `Suppose`, and `If`;
- reject citation/reference contexts such as `illustrates Theorem 261`, `By Theorem 64`, and prose collisions like `example 2x1`;
- apply the same anchor-context guard after OCR label/number repair.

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

Interpretation:

- The residual v76 drift is not solved by broader OCR repair; it comes from citation/reference contamination.
- Semantic registry extraction must distinguish marker occurrences from statement anchors.
- Anchor-context guards remove this measured drift while preserving the audited semantic-block task.

## v78: Web Semantic Anchor-Context Regression

Research question:

> Can the v77 anchor-context guard be promoted into the actual web semantic evidence path without breaking existing semantic queries?

Status: completed.

Method:

- replace the web semantic block matcher's raw string hit with anchor-context validation;
- rerun the v74 OCR-like query-side semantic normalization regression;
- rerun the v69 semantic block web audit;
- add explicit matcher traps for valid anchors, reference citations, and prose collisions.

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

Implementation lesson:

- The first v69 regression failed for Lemma 33 and Corollary 35 because truncated retrieved chunks reserved a `chunk_id` before full semantic fallback chunks were scored.
- Moving dedupe after positive semantic scoring fixed that production bug.
- The web path now uses anchor-context semantic matching while preserving the previous semantic-block and OCR-query metrics.

## Implementation Order

1. Submission deliverables are generated: demo mp4 and slides.
2. v51 is now complete; use it as the measured automatic-structure baseline.
3. v52 is now complete; use it as the measured formula/OCR normalization benchmark.
4. v53 is now complete; the web app uses guarded formula-aware evidence reranking by default.
5. v54 is now complete; use it as the broad web top-1 evidence and safety audit.
6. v55 is now complete; use it as the validated demo-readiness audit.
7. v56 is now complete; use it as the browser-visible UI validation.
8. v57 is now complete; use it as the measured caption/table metadata-contamination bottleneck.
9. v58 is now complete; use it as the guarded metadata suppression regression audit.
10. v59 is now complete; use it as the production guarded web-default audit.
11. v60 is now complete; use it as the single-line local-model structure-labeling stress test.
12. v61 is now complete; use it as the negative raw-context-window result.
13. v62 is now complete; use Qwen2.5-1.5B feature hints as the best model-assisted structure proposal baseline, and do not use 0.5B for feature-heavy structure labeling.
14. v63 is now complete; use header-suppression exercise repair as the current solution-manual exercise-anchor candidate.
15. v64 is now complete; use `axiom/data/processed_exercise_anchor_guard_v0` as the repaired processed root.
16. v65 is now complete; the web app and launch script default to the exercise-anchor guarded root.
17. v66 is now complete; use it as the presentation-quality audit for final web answers.
18. v67 is now complete; use it as the direct-answer and focused-evidence audit.
19. v68 is now complete; use it as the natural-query robustness audit.
20. v69 is now complete; use it as the semantic block target audit.
21. v70 is now complete; use hierarchy-aware cross-parser semantic registry induction as the parser-level version of v69's web-time semantic-block repair.
22. v71 is now complete; use semantic-marker OCR normalization plus hierarchy-aware parser consensus as the controlled OCR-like robustness audit for semantic registries.
23. v72 is now complete; use semantic-number OCR normalization plus hierarchy-aware parser consensus as the controlled OCR-like identifier robustness audit.
24. v73 is now complete; use it to show that OCR repair needs precision guards, because naive repair can pass target coverage while creating spurious registry entries.
25. v74 is now complete; use it as the web query-side OCR-like semantic target normalization audit.
26. v75 is now complete; use it as the combined semantic OCR damage audit showing that label, number, hierarchy, and precision guards must be evaluated separately.
27. v76 is now complete; use it as the selective guard refinement that reduces v75 missing clean pairs from 14 to 1 without increasing extra pairs.
28. v77 is now complete; use it as the anchor-context guard showing that remaining semantic registry drift is citation/reference contamination, not just OCR-number repair.
29. v78 is now complete; use it as the web production regression showing anchor-context matching plus fallback dedupe repair preserves v69/v74 metrics.
30. v79 is now complete; use it as the broad natural-query web regression showing the v78 anchor-context web path preserves v68 metrics.
31. v80 is now complete; use it as the unified OCR-like structure-surface audit showing the remaining multi-surface bottlenecks and the real-OCR limitation.
32. v81 is now complete; use it as the small local real-OCR feasibility probe using macOS Vision over rendered PDF pages.
33. v82 is now complete; use it as the final structure-confidence audit showing that suspicious metadata is removed, while section suppression and solution exercise-anchor gaps remain measured bottlenecks.
34. v83 is now complete; use it as the general concept QA audit showing that the web app answers ordinary English/Korean linear-algebra questions with explanatory first lines and grounded evidence.
35. v84 is now complete; use it as the broad concept bridge audit showing that chunk-level concept metadata must be promoted into query-time targets for questions such as rank-nullity, null space, linear transformation, and inner product.
36. v85/v85b is now complete; use it as the free/open-weight generator comparison on the fixed v84 structure-aware retrieval path. The diagnostic `selected_k=1` run exposes a context-width bottleneck, while `selected_k=3` reaches evidence support 1.000 and separates GPT-2/Qwen0.5B/Qwen1.5B generation quality.
37. v86 is now complete; use it as the structured generation scaffold audit showing that canonical answer facts plus concept-supporting multi-citations recover Qwen0.5B and Qwen1.5B to final support 1.000 on the fixed v85b evidence path.
38. Next implementation target: integrate the v86 scaffold into the web local-model answer path and audit the browser-visible behavior. Keep paid API comparison out of scope unless the user explicitly reopens it.

## Final Framing

The project should be presented as:

> A local research prototype showing that mathematical PDF RAG is limited by automatic structure induction. The contribution is the measured failure-and-repair path from raw parser output to guarded web QA, using free parsers and small open-weight models.

It should not be presented as:

> A universal chatbot over every PDF, or a production replacement for commercial Document Parse systems.
