# LinearAXIOM Status

Updated: 2026-06-21

## Current State

- Active project has been pivoted from discrete-math grading to structure-aware linear-algebra RAG.
- Previous AXIOM grading/discrete-math materials were moved to `_archive_previous_work_20260611/`.
- Current code tree has been reduced to RAG-common modules plus `linear_structuring.py`.
- Linear-algebra corpus variants have been generated locally.
- v1, v2, v3, v4, and v5 retrieval experiments have been reproduced or executed on the GPU server.
- v6 citation-grounded generation has been executed on the GPU server.
- v7 noisy-context citation-control generation has been executed on the GPU server.
- v8 adaptive citation-gate generation has been executed on the GPU server.
- v9 evidence-support verification has been executed on the GPU server.
- v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, and v20b have been executed on the GPU server.
- v21 result: v21 extends the unseen holdout check with a fresh `v20`-naming dataset split. It reaches 1.000 targeted support across clean, same-source-noise, and cross-source-noise conditions; citation error is 0.000; unsupported false-answer rate remains 0.000; unsupported refusal remains 1.000.
- v22-1/22-2 and v22-3 adaptive graph routing 실험이 완료되었고, v22-3는 `linear_algebra_v19_unseen_holdout_retrieval_v0.jsonl`에서 validation 기반으로 임계치 안정성을 검증했다.
- v22-4/v23/v24까지 완료했다. 기본 adaptive graph threshold는 `0.5`로 결정했고, v23 audit snapshot은 PASS 30/30, v24 final consistency check는 run/doc failure 0이다.
- v25/v26에서 oracle expected metadata 의존 병목을 확인하고, selective query-derived metadata로 회복했다. Blind evidence-package support는 0.833, selective query recovery는 1.000이다.
- v27-v29에서 query-derived recovery를 실제 generation까지 확장했다. v27 selective query는 final generation support를 0.667(blind)에서 0.833으로 올렸고, v28 naive expansion은 canonical-section drift 때문에 0.833에 머물렀으며, v29 refined query parser는 evidence-package support 1.000, final generation support 1.000, unsupported refusal 1.000을 달성했다.
- v30-v34에서 fresh holdout generalization을 검증했다. v30/v31은 refined parser coverage 병목으로 final generation 0.55에 그쳤고, v32 registry 0.75, v33 disambiguated registry 0.95, v34 unicode formula normalization 1.00으로 순차 회복했다. v34는 clean/same-source-noise/cross-source-noise 모두 evidence support 1.000, final generation 1.000, unsupported refusal 1.000이다.
- v35-v39에서 Upstage-oriented local extension을 진행했다. Document Parse-style 구조 benchmark, auto registry benchmark, Korean/mixed-language query eval, local model comparison, latency/context metrics를 추가했다.
- Latest result: 자동 registry는 evidence support 0.300으로 manual registry 1.000에 크게 못 미쳤다. Korean localized registry는 evidence support를 1.000으로 회복했지만, Qwen2.5-1.5B local generation은 final 0.750에 머물렀다. Qwen2.5-1.5B는 English fresh holdout에서 final 0.950으로 0.5B의 0.400보다 훨씬 강했지만 평균 latency는 9.58초로 증가했다. Upstage/OpenAI API 비교는 유료 API 사용이 필요하므로 이번 실험 스택에서 제외한다.
- v42에서 OCR-like parser structure benchmark를 추가했다. Raw OCR-like heading/exercise corruption은 section/exercise anchors를 1.000에서 0.000으로 붕괴시켰고, lightweight normalization은 anchors를 1.000으로 회복했다. 구현 중 macOS 분해형 한글 파일명이 solution manual role detection을 깨는 실제 Unicode 병목도 발견하여 `source_role()`에 NFC normalization을 적용했다.
- v43에서 parser-assisted registry induction을 추가했다. v36식 naive auto registry는 0.300, pure parser phrase registry는 0.500에 그쳤지만, alias-seeded concept matching + parser-induced locations는 0.950, parser-validated section prior는 1.000 evidence support까지 회복했다. 결론은 자동 구조화의 병목이 "location/evidence induction"보다 "query alias induction + section disambiguation" 쪽으로 좁혀졌다는 것이다.
- v44/v45에서 실제 무료 PDF parser adapter를 비교하고 병목을 하나 개선했다. v44 strict mode에서 `pypdf`와 Poppler는 텍스트는 읽었지만 solution heading을 `2.1 Fields`처럼 inline으로 뽑아 solution-exercise chunks가 0개가 되었고 exercise anchors가 1.000에서 0.000으로 붕괴했다. v45 inline heading recovery를 적용하자 `pypdf` 810개, Poppler 808개 solution-exercise chunks가 회복되고 세 adapter 모두 section/exercise anchors 1.000, full support 0.531로 맞춰졌다.
- v46에서 real parser output 위에 registry/evidence selection을 stress-test했다. Strict mode에서는 `pypdf`/Poppler의 solution exercise 0개 병목 때문에 audited localized registry도 evidence support 0.812에 막혔지만, inline recovery 후에는 세 parser 모두 localized registry support 1.000으로 회복했다. 그 다음 병목은 parser가 아니라 multilingual alias induction이다: parser phrase registry는 0.438, seeded parser validated는 English 1.000/Korean 0.667, localized registry upper bound는 English/Korean 모두 1.000이다.
- v47에서 free local small model을 localized alias proposal로 제한적으로 사용했다. Model-only Qwen 0.5B/1.5B는 각각 evidence support 0.750/0.833으로 불안정했지만, deterministic parser를 먼저 쓰고 비는 경우에만 model fallback을 쓰면 0.917로 상승했다. 두 모델 후보를 union해서 parser-validated selector에 넘긴 최종 hybrid는 Korean/mixed evidence support 1.000, unsupported empty 1.000을 달성했다.
- v48에서 fresh Korean/localized alias holdout을 새로 만들고 v47 전략의 일반화를 검증했다. 기존 seeded parser는 0.200, localized registry는 0.400, two-model union만으로는 0.750에 머물렀다. 실패 분석 후 query formula/keyword/Unicode signal guard와 context-aware disambiguation을 추가하자 `hybrid_query_signal_model_alias_union`이 evidence support 1.000, unsupported empty 1.000으로 회복했다.
- v49에서 v48 라우터를 실제 웹 QA 경로에 연결하고 user-facing safety를 평가했다. Legacy web path는 answerable evidence support를 1.000까지 올려도 unsupported 질문 4/4개에 evidence를 붙이는 문제가 있었지만, out-of-scope/no-target web gate를 추가한 guarded path는 `v48_query_signal_model_alias_union`에서 evidence support 1.000, unsupported empty 1.000, unsupported false evidence 0.000을 달성했다.
- v51에서 automatic layout structure benchmark를 추가했다. Strict line detection은 `pypdf` section/exercise F1 0.084/0.041, Poppler 0.039/0.000으로 붕괴했지만 inline heading detection은 각각 0.919/0.949, 0.944/0.966으로 회복했다. 반면 formula target recall은 대부분 0.333, pypdf normalized inline도 0.556에 그쳐 다음 병목이 formula/OCR normalization임을 보였다.
- v52에서 formula/OCR normalization benchmark를 추가했다. 기존 literal normalization은 global target recall 0.333, expected-section target recall 0.231에 머물렀지만, transpose/Greek/minimal-polynomial/perpendicular notation을 다루는 formula alias normalization은 PyMuPDF/pypdf/Poppler 모두에서 global/section recall 1.000을 달성했다. 구현 중 `XDX`가 `ex dx`에 걸리는 false positive를 발견해 target-specific guarded matching으로 보정했다.
- v53에서 formula-aware evidence path를 웹 선택 경로에 통합했다. Current guarded path는 formula row에서 evidence support 1.000이지만 top-1 support 0.931, top-1 formula hit 0.793에 그쳤고, guarded current+formula reranking은 evidence/top-1/formula/top-1-formula 모두 1.000을 달성하면서 unsupported false evidence 0.000을 유지했다. Unguarded formula-only search는 unsupported false evidence 1.000이라서 formula matching은 반드시 web safety gate와 결합해야 함을 보였다.
- v54에서 broader web top-1 audit를 추가했다. 첫 실행은 over-broad concept routing과 out-of-domain unsupported traps 때문에 guarded formula top-1 support 0.808, unsupported false evidence 0.308에 머물렀다. 이후 projection/Gram-Schmidt/spectral theorem/QR/subspace/determinant/linear-independence disambiguation, invalid section/exercise guard, out-of-scope guard, formula rerank gating을 적용하자 current guarded formula-aware web path가 65개 row에서 evidence support/top-1 support/top-1 section/top-1 exercise/unsupported empty 모두 1.000, unsupported false evidence 0.000을 달성했다.
- v55에서 demo-oriented web user audit를 추가했다. 교재 개념, solution manual, formula notation, 한국어/영어 alias, invalid section, unsupported trap을 포함한 18개 사용자형 질문에서 demo-ready 1.000, answerable evidence/top-1 support 1.000, unsupported empty 1.000, citation clean 1.000을 달성했다. 첫 질문 cold-start latency는 21.39초였지만, local alias model이 로딩된 뒤 warm average latency는 0.51초였다.
- 제출 패키징을 추가했다. 요약 슬라이드는 `outputs/linearaxiom_final_summary_slides.pptx`, 데모 영상은 `outputs/linearaxiom_web_demo.mp4`에 생성했다. 데모 녹화 중 Gradio 5.9.1/Python 3.14 queue lock 이슈가 발생해 `web_app.py`의 버튼 이벤트를 `queue=False`로 바꿔 UI 실행 경로를 안정화했다.
- v56에서 실제 브라우저 UI end-to-end audit를 추가했다. v55가 backend function audit였다면, v56은 서버 startup, Gradio 입력, Ask 버튼 이벤트, answer/evidence/status 렌더링, unsupported refusal까지 검증한다. normal equations, Section 4.6 Exercise 2 solution, Fourier/Parseval refusal 3개 case에서 UI OK rate 1.000, failed IDs []를 달성했다.
- v57에서 caption/table 구조화 오염 benchmark를 추가했다. 이 실험은 점수를 더 올리는 실험이 아니라, 자동 구조화가 그림 축 라벨, caption 문장, 표의 숫자 값을 section metadata로 잘못 승격시키는 병목을 계량화한다. Production `graph_section`에서는 figure/table content가 581/1583 chunks(36.7%)에 있지만, 실제 suspicious section metadata는 91/1583 chunks(5.7%)로 국소화되었다. 대표 오류는 `section_label=2.5, section_title=x`(Figure 1.2/1.3 축 라벨 오염), `section_label=1.9156`(solution table 숫자 오염), `section_title=FIGURE 2.7` 같은 caption 승격이다. 결론은 caption/table 텍스트는 evidence로 보존하되, low-trust section label/title은 검색 metadata로 쓰기 전에 guard/suppression을 걸어야 한다는 것이다.
- v58에서 v57 병목을 실제 guarded metadata suppression으로 보완했다. `axiom/data/processed_caption_table_guard_v0`를 생성하고, suspicious chunk의 원문은 보존하되 `section_label_raw`, `section_title_raw`, `exercise_label_raw`로 원 metadata를 남긴 뒤 검색용 `section_label`, `section_title`, `exercise_label`은 억제했다. 전체 6850개 chunk 중 metadata 199개(2.9%)를 억제하고 duplicate chunk id 1003개(14.6%)를 unique id로 보정했다. 그 결과 `section` suspicious 17->0, `solution` 91->0, `graph_section` 91->0, duplicate IDs도 모두 0이 되었다. Broad web 65개와 demo web 18개는 guarded root에서도 evidence/top-1/demo-ready 1.000을 유지했고, contamination traps는 baseline unsupported empty 0.333에서 guarded 1.000으로 회복했다.
- v59에서 v58 guarded root를 실제 production web default로 승격했다. `axiom.web_app.DEFAULT_PROCESSED_ROOT`와 `axiom/scripts/run_web_app.sh` 기본 `PROCESSED_ROOT`가 모두 `axiom/data/processed_caption_table_guard_v0`를 바라보도록 바꾸고, production default 경로에서 broad web 65개, demo web 18개, contamination trap 3개를 재검증했다. App/script/default contract가 모두 통과했고 broad/demo evidence, top-1, demo-ready, unsupported empty, expected refusal는 1.000을 유지했다.
- v60에서 무료/로컬 소형 모델을 parser-line 구조 라벨 제안자로 쓰는 stress test를 추가했다. `pypdf`와 Poppler `normalized_inline` parser line에서 heading/exercise/theorem/example/proof/formula/irrelevant 라벨을 균형 있게 56개 샘플링하고, Qwen2.5-0.5B와 1.5B가 직접 분류하게 했다. 모델 단독 accuracy는 0.500/0.589, irrelevant line을 구조 라벨로 잘못 붙이는 비율은 1.000/0.875로 높았다. Parser/rule guard를 붙이면 accuracy는 0.643/0.714로 오르고 guarded false structural은 0.000으로 떨어졌지만, structural recall은 0.583/0.667에 머물렀다. 결론은 작은 모델은 후보 제안자로 쓸 수는 있지만, 구조 라벨의 최종 판정자는 parser/evidence validator여야 하며 다음 병목은 context-window 기반 recall 개선이다.
- v61에서 v60의 다음 가설인 raw context-window 구조 라벨링을 검증했다. 같은 56개 샘플에서 single-line prompt와 이전/다음 2줄 context-window prompt를 비교했는데, raw context는 오히려 성능을 떨어뜨렸다. Qwen2.5-0.5B는 guarded accuracy 0.679->0.357, structural recall 0.625->0.250으로 하락했고, Qwen2.5-1.5B도 guarded accuracy 0.732->0.589, structural recall 0.688->0.521로 하락했다. 1.5B는 3개 structural sample을 회복했지만 11개 새 structural failure를 만들었다. 결론은 "더 많은 raw context"가 아니라 current-line parser features, section state, distilled neighbor signals처럼 선택적으로 정리된 context가 필요하다는 것이다.
- v62에서 v61의 실패를 distilled parser-feature prompt로 보완했다. 같은 56개 샘플에서 `single_line`, raw `context_window`, `feature_hints`를 비교했고, feature hint는 모델 용량에 따라 결과가 갈렸다. Qwen2.5-0.5B는 feature hint에서도 guarded accuracy 0.375, structural recall 0.271로 실패했지만, Qwen2.5-1.5B는 guarded accuracy 0.732->0.857, guarded macro F1 0.704->0.810, structural recall 0.688->0.833으로 상승했다. Guarded false structural은 계속 0.000이었고, 1.5B feature hint는 7개 structural failure를 회복하면서 새 structural failure를 만들지 않았다. 남은 실패는 모두 exercise-anchor row라서 다음 병목은 bare-number solution exercise boundary를 deterministic parser anchor나 specialized candidate generator로 더 강하게 복구하는 것이다.
- v63에서 남은 exercise-anchor 병목을 직접 보완했다. v62의 `feature_hints` 출력에 대해 naive exercise override, trailing-dot section/page header suppression, stricter conservative repair를 비교했다. Qwen2.5-1.5B는 audited label 기준 v62 feature hints accuracy 0.857에서 header-suppression repair 1.000으로 회복했다. 다만 naive override는 `3.10. GRAPH THEORY 85` 같은 section/page header를 exercise로 받아들이는 가짜 만점 위험이 있었고, strict repair는 `8.`처럼 다음 줄에 이어지는 진짜 exercise 시작을 과도하게 버렸다. Corpus-level에서는 pypdf precision/F1이 0.922/0.928에서 0.931/0.929로 소폭 개선됐고, Poppler는 precision 0.982->0.988로 오르지만 F1은 0.964로 거의 유지됐다. 결론은 header-suppression repair를 현재 후보로 두고, 다음에는 guarded root에 통합한 뒤 broad/demo/trap web audit를 다시 돌려야 한다는 것이다.
- v64에서 v63 repair를 실제 guarded processed root에 통합했다. `axiom/data/processed_caption_table_guard_v0`에서 `axiom/data/processed_exercise_anchor_guard_v0`를 만들고, false exercise-header metadata 62개(전체 6850 chunks 중 0.9%)를 suppress했다. Broad web, demo web, contamination traps는 모두 기존 1.000 behavior를 유지했고, targeted exercise-header cases는 baseline demo-ready 0.667 및 selected suppressed chunks 4개에서 repaired demo-ready 1.000 및 selected suppressed chunks 0개로 회복했다.
- v65에서 `axiom/data/processed_exercise_anchor_guard_v0`를 실제 production web default로 승격했다. `axiom.web_app.DEFAULT_PROCESSED_ROOT`, `axiom/scripts/run_web_app.sh`, production experiment root가 모두 새 root를 바라보는 contract를 통과했고, broad/demo/trap audit도 production default에서 계속 통과했다.
- v66에서 최종 웹 답변의 presentation 품질을 별도 감사했다. Evidence support와 top-1 support는 이미 1.000이었지만, raw parser display에는 PDF control glyph와 ligature가 섞여 raw presentation-ready/display-noise-free가 0.389에 머물렀다. `web_app.py`에 display sanitizer를 추가해 `\x02/\x03`, `\x04/\x05`, `\x13/\x14` 같은 bracket glyph와 `fi/ffi` ligature를 정리했고, sanitized presentation-ready와 display-noise-free가 모두 1.000으로 회복됐다. 검색 evidence와 unsupported safety는 그대로 1.000을 유지했다.
- v67에서 답변 직접성과 evidence snippet focus를 개선했다. 기존 Evidence-only 답변은 안전했지만 첫 줄이 길고, selected chunk 앞부분만 보여줘 실제 질문 관련 문장/수식이 뒤에 묻히는 경우가 있었다. `extractive_answer()`를 짧은 답변 첫 줄 + focused evidence window + citations 형식으로 바꾸고, `focused_evidence_snippet()`으로 concept/query/formula marker 주변을 보여주게 했다. Direct first-line rate는 0.000->1.000, snippet expected-marker rate는 0.667->1.000, 평균 첫 줄 길이는 602.7자->42.5자로 개선됐고, demo-ready/evidence support/top-1/unsupported empty는 모두 1.000을 유지했다.
- v68에서 최종 웹 질의의 자연어/축약 표현 견고성을 감사했다. 사전 probing에서 `What is a subspace?`가 orthogonal complement/projection 쪽으로 과특화되고, `What are eigenvalues and eigenvectors?`가 characteristic polynomial/spectral theorem으로 밀리며, `exercise 2 in section 4.6`와 `4.6 #2`를 explicit target으로 읽지 못하는 병목을 확인했다. `extract_section_exercise()`의 reversed/compact parser와 query-signal suppression을 보완한 뒤 18개 자연어/unsupported row에서 demo-ready, answerable evidence support, top-1 support, answer-term presence, citation clean, unsupported empty selection이 모두 1.000을 달성했다.
- v69에서 정의/정리/따름정리/보조정리/예제 같은 semantic block target을 웹 검색 구조에 추가했다. 현재 PDF에는 `Deﬁnition/deﬁnition` ligature가 397회 있고 plain `Definition`은 0회라서, normalization 없이 `Definition 159` 같은 질의가 구조화되지 않았다. 실제 baseline은 `Definition 159`를 characteristic polynomial evidence로 잘못 보내거나 `Theorem 7`, `Corollary 389`를 no-target으로 거절했고 answerable semantic support/top-1 support가 0.000이었다. `web_app.py`에 ligature-normalized semantic marker matching, numeric-boundary check, section-qualified semantic fallback을 추가한 뒤 semantic-block guarded 경로는 demo-ready, semantic support, top-1 semantic support, top-1 section match, unsupported empty selection, citation clean을 모두 1.000으로 회복했다.
- v70에서 v69의 semantic-block 보완을 웹 fallback이 아니라 자동 registry induction 문제로 다시 정식화했다. `pypdf_inline` raw plain single-parser registry는 ligature 때문에 answerable semantic target coverage/section match가 0.600에 머물렀고, ligature-normalized single parser는 0.900까지 오르지만 `Theorem 2 in Section 2.1.2`를 놓쳤다. 세 parser의 flat consensus도 PyMuPDF는 `2.1.2`, pypdf/Poppler는 부모 `2.1`로 잡는 subsection drift 때문에 0.900에 막혔다. 새 `hierarchical_cross_parser_consensus_2plus`는 부모-자식 section reconciliation을 적용해 answerable coverage, section match, semantic-missing rejection, out-of-scope target presence를 모두 1.000으로 회복했다. Numeric-boundary audit에서는 substring matching이 102 hits 중 88 collision을 만들며 `Definition 1`, `Theorem 2`, `Theorem 7` 등을 `Definition 10/100`, `Theorem 20/70` 류로 오염시킬 수 있음을 계량화했다.
- v71에서 semantic block registry induction을 OCR-like marker corruption 아래에서 stress-test했다. `Definition`, `Theorem`, `Corollary`, `Lemma`, `Example` 라벨을 `Def1 ni tion`, `The0 rem`, `Coro11ary` 같은 confusable form으로 깨뜨리자 raw hierarchy-aware registry는 1080개 chunk에서 entries 0개, answerable coverage/section match 0.000으로 붕괴했다. Semantic-marker OCR normalizer를 먼저 적용하면 single-parser는 0.900까지 회복하지만 v70의 subsection drift 1건은 여전히 놓치고, hierarchy-aware cross-parser consensus까지 결합하면 answerable coverage, section match, missing rejection이 모두 1.000으로 회복된다. 이는 full scanned OCR 해결 주장이 아니라, 자동 구조화에서 semantic marker normalization이 필요한 병목임을 보이는 controlled OCR-like benchmark다.
- v72에서 semantic block 번호 자체가 OCR-like하게 깨지는 경우를 추가로 검증했다. `159`, `7` 같은 identifier를 `lSg`, `T` 같은 confusable form으로 바꾸자 raw hierarchy-aware registry는 다시 entries 0개, answerable coverage/section match 0.000으로 붕괴했다. Conservative number OCR normalizer를 적용하면 single-parser는 0.900까지 회복하고, hierarchy-aware cross-parser consensus를 결합하면 answerable coverage, section match, missing rejection이 모두 1.000으로 회복됐다. 결론은 semantic block 구조화에는 label normalization뿐 아니라 numeric identifier normalization도 필요하고, 이 역시 parser section drift와 분리해서 다뤄야 한다는 것이다.
- v73에서 v72의 숨은 precision 병목을 계량화했다. Naive number OCR repair는 answerable coverage/section match/missing rejection을 모두 1.000으로 만들지만, clean registry 대비 extra target-section pair 40개를 만들고 `Theorem 70` 후보 수를 2개에서 8개로 부풀렸다. Guarded number repair는 audited target coverage, section match, missing rejection을 1.000으로 유지하면서 extra target-section pair를 0으로 줄였다. 다만 전체 registry 기준 clean pair 14개를 놓쳐 precision-recall trade-off가 남는다. 따라서 OCR-number repair는 단순히 더 많이 복구하는 방식이 아니라, prose-like false positives를 막는 guard와 함께 설계해야 한다.
- v74에서 parser-output repair를 실제 웹 query parser까지 확장했다. `Def1 ni tion lSg`, `The0 rem T`, `Coro11ary E8g`, `Lem ma EE`, `Examp1e B in Section 2.3` 같은 OCR-like user queries에 대해 기존 exact semantic parser의 answerable target match는 0.167에 그쳤지만, `web_app.py`의 guarded label/number normalization 후에는 target match, top-1 semantic support, top-1 section match가 모두 1.000이 됐다. 동시에 `Which theorem to use...`, `Which definition is used...` 같은 prose-like false target trap은 semantic target으로 오인하지 않았고, `Transformer attention head` out-of-scope query는 recovered semantic target이 있어도 `out_of_scope_guard`로 거절됐다.
- v75에서 semantic label과 numeric identifier가 동시에 OCR-like하게 깨지는 결합 손상을 검증했다. Raw hierarchy-aware registry는 entries 0개, answerable coverage/section match 0.000으로 붕괴했고, label-only repair와 number-only repair도 각각 answerable coverage 0.000에 머물렀다. Combined repair는 audited coverage/section/missing rejection을 1.000으로 회복하지만 naive repair는 extra target-section pair 45개를 만든다. Guarded combined repair는 이 extra pair를 4개로 줄이면서 audited metrics 1.000을 유지했고, clean pair 14개를 놓치는 global recall trade-off를 드러냈다. 결론은 semantic OCR repair를 하나의 마법 normalization으로 보지 말고 label, identifier, hierarchy, precision guard를 분리해서 audit해야 한다는 것이다.
- v76에서 v75 guarded repair의 recall 손실을 더 좁게 보정했다. v73/v75 guard는 `theorem to` 같은 prose false positive를 막기 위해 lower-case only token을 거절하지만, controlled OCR에서는 `11 -> ll`, `19 -> lg`, `99 -> gg`처럼 진짜 semantic number도 lower-case only가 된다. Strict guard가 거절한 뒤에도 `l/g`로만 구성된 후보만 선택적으로 허용하자 missing clean target-section pair가 14개에서 1개로 줄었고, extra target-section pair는 4개로 늘지 않았다. Audited coverage/section/missing rejection은 계속 1.000이지만, extra 4개와 missing 1개가 남아 general OCR 구조화는 아직 완전 해결이 아니다.
- v77에서 남은 pair drift가 OCR-number 문제가 아니라 marker occurrence와 block anchor를 구분하지 못한 문제임을 확인했다. `illustrates Theorem 261`, `By Theorem 64` 같은 참조 문장은 semantic block 시작이 아니고, `example 2x1` 같은 일반 문장도 `Example 2`가 아니다. Statement-opening cue(`Let`, `Suppose`, `If` 등)와 reference-prefix guard를 추가하자 anchor-context clean registry는 entries 746->561, unique targets 544->526으로 오염을 줄이면서 audited coverage/section/missing rejection을 1.000으로 유지했다. OCR-repaired anchor registry도 동일하게 entries 561/targets 526이 되었고 anchor-clean 대비 extra/missing target-section pair가 0/0이었다.
- v78에서 v77 anchor-context guard를 실제 `web_app.py` semantic evidence matcher에 적용했다. 첫 v69 회귀는 Lemma 33/Corollary 35에서 실패했는데, 원인은 anchor guard 자체가 아니라 truncated retrieved chunk가 같은 `chunk_id`를 먼저 `seen` 처리해 full semantic fallback chunk를 막는 production bug였다. `select_semantic_block_evidence()`에서 semantic score가 양수인 후보만 dedupe하도록 고치자 v69 semantic_block_guarded demo-ready/support/top-1 section이 다시 1.000이 되었고, v74 OCR-like query regression도 1.000을 유지했다. Matcher-level trap 6개에서는 valid anchor match 1.000, reference/prose rejection 1.000을 달성했다.
- v79에서 v78 웹 변경이 semantic-block 전용 데모만 통과한 것이 아닌지 확인하기 위해 v68 자연어 웹 질의 audit을 다시 실행했다. 18개 자연어/축약/unsupported row에서 demo-ready, answerable evidence support, top-1 support, answer-term presence, citation clean, unsupported empty selection이 모두 1.000을 유지했다. 즉 anchor-context matcher와 dedupe fix는 넓은 최종 웹 질의 경로에도 회귀를 만들지 않았다.
- v80에서 지금까지 분리되어 있던 OCR-like 구조화 실험을 하나의 structure-surface audit로 묶었다. Raw OCR-like corruption은 section heading, solution exercise anchor, semantic block registry를 0.000으로 무너뜨리고, formula literal section recall은 0.231에 머문다. Repair 후 section/exercise/formula/semantic audited surface는 1.000까지 회복되지만, row full support는 0.531에 남아 anchor 회복만으로는 충분하지 않다. 또한 semantic naive repair는 extra target-section pair 45개를 만들고, guarded repair 4개, anchor-context pair drift 0개로 줄어든다. 로컬에는 Tesseract가 없어 이 결과는 실제 scanned-OCR benchmark가 아니라 synthetic/free-parser OCR-structure audit라는 한계도 명시했다.
- v81에서 Tesseract 대신 macOS 기본 Vision OCR을 사용하는 작은 real-OCR feasibility probe를 추가했다. PyMuPDF로 실제 textbook/solution PDF 4페이지를 렌더링하고, Swift helper(`macos_vision_ocr.swift`)로 Apple Vision OCR을 실행했다. `subspace`, `Definition 159`, `normal equations`, solution-page eigenvalue/diagonalizable 표본에서 parser recall과 Vision OCR recall이 모두 1.000이었다. 단, 표본 4페이지의 feasibility check이지 scanned-PDF 전체 벤치마크는 아니다.
- v82에서 OCR 확장이 아니라 최종 구조화 산출물의 confidence audit를 추가했다. `processed_exercise_anchor_guard_v0`는 page/fixed/section/solution/graph_section 전체에서 suspicious section metadata 0개를 유지하지만, section 전략은 textbook section metadata suppression 17개, solution/graph_section은 solution exercise metadata missing 120/98개를 남긴다. Semantic registry는 anchor-context guard로 entries 746->561, ambiguous targets 147->31로 줄어들며 audited coverage/section/missing rejection 1.000과 OCR-repaired pair drift 0/0을 유지한다. 결론은 다음 병목이 새 OCR 엔진이 아니라 구조 신호별 confidence/risk routing이라는 것이다.
- v83에서 사용자가 지적한 "위치 검색보다 일반 선형대수 질문에도 답할 수 있어야 한다"는 사용성 병목을 보완했다. `query_signal_concepts()`에 basis/dimension/linear independence 등 일반 개념 trigger를 추가하고, Evidence-only answer surface가 `Answer: subspace.` 같은 빈약한 첫 줄 대신 정의형 설명을 생성하도록 `concept_explanation()`을 추가했다. 15개 일반 개념 QA row(영어 정의/공식/정리/방법, 한국어 정의, unsupported 포함)에서 demo-ready, evidence support, explanatory first-line, top-1 source/section, unsupported empty selection, citation clean이 모두 1.000을 달성했다. Warm avg latency는 0.21초였다.
- v84에서 v83 이후 남은 query-to-structure coverage 병목을 분리했다. 기존 query-signal-only 경로는 `rank-nullity`, `null space`, `linear transformation`, `inner product` 같은 실제 학생 질문에서 answerable selected 0.533, evidence support 0.400, demo-ready 0.294에 머물렀다. 그런데 이 개념들은 이미 chunk-level 구조 metadata에는 존재했으므로, `build_chunk_concept_registry()`와 broad concept bridge를 추가해 chunk concepts를 runtime query registry로 승격했다. 17개 broad concept bridge row에서 broad_chunk_bridge는 selected/evidence/explanatory first-line/top-1 section/unsupported empty/demo-ready를 모두 1.000으로 회복했고, selection 7개 row 및 demo-ready 12개 row를 baseline 대비 복구했다.
- v85/v85b에서 무료/open-weight 생성 모델 다양성을 고정 evidence path 위에서 비교했다. 처음 `selected_k=1` run은 evidence support 0.750으로 실패해 일반 개념 질문에는 top-1 chunk 하나가 너무 좁다는 병목을 드러냈고, `selected_k=3`으로 근거 폭만 넓힌 v85b는 evidence support와 unsupported refusal을 모두 1.000으로 회복했다. 같은 근거 위에서 GPT-2 final generation support는 0.000, Qwen2.5-0.5B는 0.500, Qwen2.5-1.5B는 0.750이었다. 결론은 무료 모델도 품질 차이가 크지만, 모델 비교는 구조화/evidence context를 고정한 뒤 해야 한다는 것이다.
- v86에서 v85b 이후 남은 generation-interface 병목을 보완했다. 작은 모델에 raw evidence를 더 주는 대신 runtime concept/formula 신호를 canonical answer facts로 만들고, concept-supporting evidence와 canonical-section evidence를 함께 cite하는 structured scaffold를 추가했다. 그 결과 Qwen2.5-0.5B는 plain final support 0.500에서 scaffolded 1.000으로, Qwen2.5-1.5B는 0.750에서 1.000으로 회복했고 unsupported refusal은 계속 1.000이었다. 남은 해석은 "모델이 PDF를 혼자 이해한다"가 아니라, 구조화된 evidence와 citation aggregation이 작은 무료 모델의 답변 실패를 줄인다는 것이다.
- v87에서 v86 scaffold를 실제 `Local model` 웹 답변 경로에 통합하고 감사했다. 첫 실행은 rank-nullity, Gram-Schmidt, 한국어 basis query에서 웹 런타임 개념 정규화가 실패했지만, rank-nullity->rank, gram schmidt->gram-schmidt, plain basis query의 alias drift suppression을 적용한 뒤 evidence support/final support/unsupported refusal/citation clean이 모두 1.000으로 회복됐다.
- v88에서 사용자 지적에 맞춰 단일 모델 의존성을 다시 점검했다. 같은 웹 경로에서 GPT-2, Qwen2.5-0.5B, Qwen2.5-1.5B를 비교했고 세 모델 모두 최종 bounded metrics는 1.000을 달성했다. 하지만 action 분포는 달랐다: GPT-2는 answerable 8개 모두 template scaffold에 의존했고, Qwen0.5B는 주로 citation repair가 필요했으며, Qwen1.5B는 3개를 scaffold generation 그대로 통과했다. 따라서 결론은 모델 하나가 충분하다는 것이 아니라, 구조화된 evidence/scaffold/verifier가 모델 차이를 흡수한다는 것이다.
- v89에서 compact generator set을 넘어 v68 natural web queries, v83 general concept QA, v84 broad concept bridge를 합친 50개 사용자형 질문으로 `Local model` 웹 경로를 넓게 감사했다. 첫 run은 final support 0.650으로 실패해 canonical answer fact coverage, query over-targeting, citation-section aggregation 병목을 드러냈다. `web_app.py`에 broad concept canonical facts, explicit phrase guards, primary-section multi-citation을 추가한 최종 run은 evidence support/final support/unsupported refusal/citation clean을 모두 1.000으로 회복했다.
- v89 이후 제출 데모와 슬라이드도 최신 경로에 맞춰 갱신했다. `outputs/linearaxiom_web_demo.mp4`는 이제 `Local model` 모드에서 rank-nullity, normal equations, unsupported refusal를 보여주고, `outputs/linearaxiom_final_summary_slides.pptx`의 데모/한계 슬라이드도 broad web Local-model audit 결과를 반영한다.
- v90에서 v89의 남은 reporting blind spot을 감사했다. citation-grounded support가 1.000이어도 작은 모델의 표면 문장이 canonical formula/fact를 빠뜨릴 수 있어 baseline surface precision은 0.882였다. `web_app.py`에 query-aware surface-precision guard를 추가해 QR/factorization처럼 사용자가 직접 묻는 경우에만 강한 표면 요건을 적용하고, 필요 시 structure-derived template로 fallback하도록 했다. 최종 live web path는 final support 1.000, unsupported refusal 1.000, surface precision 1.000을 달성했다.
- v91에서 v90 이후 실제 웹 UI 검증 중 발견한 least-squares projection edge case를 회귀 실험으로 잠갔다. `How does least squares use projections?`가 QR template로 오염되지는 않았지만 한때 거절되거나 generic model-fitting 표현으로 흐를 수 있었다. projection-focused least-squares query에서는 QR/normal-equation target을 strict generation target에서 제거하고, residual norm 및 column-space/projection wording을 요구하도록 surface guard를 강화했다. QR, normal equations, projection, unsupported 4개 회귀 row는 pass rate 1.000을 달성했다.
- v92에서 웹 경로가 사실상 단일 모델 데모처럼 보인다는 우려를 broad source slice로 다시 점검했다. v68/v83/v84의 50개 row에서 데이터셋별 6개씩 뽑은 18-row slice를 GPT-2, Qwen2.5-0.5B, Qwen2.5-1.5B에 동일하게 태웠고 세 모델 모두 evidence/final/refusal/citation 1.000을 달성했다. 다만 action profile은 크게 달랐다: Qwen1.5B는 direct scaffold generation 0.667, Qwen0.5B는 repair/template 의존 1.000, GPT-2는 template scaffold 의존 0.833이었다. 첫 v92 run은 `What is the null space?`에서 GPT-2 refusal와 Qwen0.5B의 "zero vector itself"식 위험 답변을 드러냈고, kernel/null-space canonical template 및 surface guard로 복구했다.
- v93에서 v92가 드러낸 GPT-2 context-window/weak-generator 병목을 운영 정책으로 보완했다. GPT-2처럼 non-instruction, short-context baseline에는 supported evidence와 canonical template이 있으면 generation을 건너뛰는 template-first guard를 적용했다. 첫 v93 run은 concept template만으로는 solution-manual exercise query 2개를 복구하지 못해 final 0.833에 머물렀지만, solution-manual worked-solution template을 추가한 뒤 18-row broad slice에서 evidence/final/refusal/citation/template-first rate가 모두 1.000이 되었다. 결론은 GPT-2가 좋은 생성기라는 뜻이 아니라, 약한 무료 baseline이 scaffold coverage와 refusal safety를 검증하는 stress tool로 유용하다는 것이다.
- v94에서 solution-manual 값 질의의 표면화 병목을 보완했다. 웹 경로는 Section 4.6 Exercise 2의 `A = X D X^{-1}` 근거를 이미 찾았지만, formula-only 질의에서는 verifier가 diagonalization witness를 요구해 거절될 수 있었다. `web_app.py`에 diagonalization value template을 추가해 selected solution-manual evidence에서 `D`와 `X`를 추출하고, `D = [[-1, 0], [0, 3]]`, `X = [[-1, 1], [1, 1]]`를 citation `[E1]`과 함께 답하도록 했다. Qwen0.5B와 GPT-2 8-row audit에서 evidence/final/refusal/citation/surface/value-surface/QR-control이 모두 1.000을 달성했고, QR 질문은 여전히 Section 9.8로 라우팅되며 Fourier out-of-scope 질문은 거절됐다.
- v95에서 단일 개념 QA를 넘어 cross-concept synthesis 병목을 보완했다. `kernel, range, rank-nullity` 연결 질문은 근거 선택은 됐지만 기존 rank-nullity 템플릿이 `range`를 빠뜨려 실패했고, `diagonalization vs SVD` 비교 질문은 SVD-only target으로 붕괴했다. 명시적 비교 질의에서는 diagonalization/SVD 두 target을 보존하고, rank/kernel/range 및 diagonalization/SVD synthesis template을 추가했다. 첫 v95 run은 Qwen0.5B가 diagonalization에서 `X`를 upper triangular matrix라고 overclaim하는 오답도 발견했고, surface guard가 이를 deterministic template으로 교체하도록 고쳤다. 최종 10-row, 2-model audit은 evidence/final/refusal/citation/surface/synthesis/single-control 모두 1.000이다.
- v96에서 "현재 실험이 선형대수 전용인가, 범용 자동 구조화인가"를 새 문서 온보딩 smoke test로 검증했다. 과제 명세 PDF 2개와 작년 extra-credit 예시 보고서 3개를 사용했고, 기존 textbook numeric section detector는 평균 heading rate 0.025로 거의 전이되지 않았지만 generic slide/report heading detector는 1.000 heading coverage를 달성했다. 첫 run은 bullet marker와 반복 footer heading 때문에 assignment 질문 검색이 실패했으나, bullet normalization, repeated-heading suppression, lightweight query expansion을 적용한 뒤 page/fixed/numeric/generic modes 모두 top-k expected-term rate 1.000, unsupported refusal 1.000을 달성했다. 결론은 선형대수 도메인 alias/verifier는 전용이지만 PDF extraction, heading induction, chunk search, refusal threshold는 새 PDF에도 전이되는 범용 구조화 레이어라는 것이다.
- v97에서 v96의 남은 수동 선택 병목을 adaptive document structure router로 보완했다. 평균 words/page, bullet/page, numeric heading rate, generic heading rate만으로 선형대수 textbook/solution sample은 `book_numeric`, 과제/작년보고서 slide PDFs는 `slide_heading`으로 7/7 분류했다. 첫 run은 `Finite fields`의 PDF ligature와 absent `Section 4.6` unsupported query가 병목이었고, ligature-aware term matching, explicit section-target injection, explicit section-missing refusal을 추가해 adaptive router의 top-k doc match, top-k expected terms, unsupported refusal을 모두 1.000으로 회복했다.
- v98에서 v97 adaptive mixed-document index를 실제 generic web QA path로 연결했다. `axiom/data/processed_adaptive_document_router_v0/adaptive_documents_v0`를 생성하고, 별도 Gradio 앱 `axiom.generic_document_web_app` 및 실행 스크립트 `axiom/scripts/run_generic_document_web_app.sh`를 추가했다. 첫 run은 evidence selection은 되었지만 answer expected-term rate가 0.167에 그쳐, 병목이 retrieval이 아니라 retrieved chunk 안에서 answer-bearing line/window를 고르는 단계임을 보였다. query expansion, topic/document reranking, focused evidence window, ligature/hyphen-normalized eval, top-2 evidence answer composition을 적용한 뒤 14-row mixed web QA audit에서 answerable selected/top-doc/answer-terms/unsupported-refusal/citation-clean/pass rate가 모두 1.000이 되었다.
- v99에서 사용자가 새로 제공한 Atkins physical chemistry PDF와 Walpole probability/statistics PDF로 fresh external PDF generalization을 검증했다. Walpole은 812쪽 중 811쪽에서 text layer가 추출되어 `book_numeric`으로 바로 구조화됐지만, Atkins는 744쪽 전체에서 추출 가능한 text page가 0개라 기존 parser path로는 구조화가 불가능했다. 이를 `ocr_required`로 자동 판정하고 macOS Vision OCR 샘플 5쪽을 page-level chunk로 보존했으며, 첫 run에서 드러난 OCR-page section merge, 목차/연습문제 번호 오염, 개인 일정 over-answer 문제를 `ocr_page` routing, external reranking, token-level support refusal, OCR-normalized eval로 보완했다. 최종 8-row 외부 PDF QA audit은 answerable selected/top-doc/answer-terms/unsupported-refusal/citation-clean/pass rate가 모두 1.000이지만, Atkins 744쪽 전체 OCR은 아직 future work로 남는다.
- v100에서 v99 외부 PDF 인덱스를 실제 user-facing Gradio 웹 표면으로 연결했다. `axiom.fresh_external_pdf_web_app`와 `axiom/scripts/run_fresh_external_pdf_web_app.sh`를 추가하고, `http://127.0.0.1:7862/`에서 HTTP 200 OK를 확인했다. 별도 web-surface audit은 답변/근거/status markdown이 모두 렌더링 가능한지, unsupported 질문은 빈 evidence로 거절되는지, 문서 상태 패널이 Atkins의 `ocr_required` 및 OCR-sample-only caveat을 표시하는지 검증했고 8-row에서 answerable selected/top-doc/answer-terms/unsupported-refusal/citation-clean/evidence-markdown/status-markdown/pass rate가 모두 1.000이었다.
- v101에서 image-only Atkins PDF의 다음 병목인 OCR coverage를 정량화했다. 기존 5-page OCR sample과 24-page selective OCR spread를 같은 page-search audit으로 비교했으며, 첫 run은 `Atkins/OCR/page` 같은 라우팅 단어가 unsupported 질문의 support로 계산되어 over-answer하는 안전성 실패를 드러냈다. `content_query_terms()`에서 문서명/상태/라우팅 단어를 support term에서 제외한 뒤 v99/v100 회귀는 1.000을 유지했고, v101은 baseline 5-page top-page match 0.208/pass 0.240에서 expanded 24-page top-page match 0.958/pass 0.920으로 개선됐다. 남은 실패(page 75/475)는 OCR-derived query terms가 너무 generic/noisy할 때 page-level OCR coverage만으로는 부족하다는 다음 병목을 보여준다.
- v102에서 v101의 남은 noisy/generic OCR term 병목을 IDF-weighted OCR anchor induction으로 보완했다. 같은 24-page Atkins OCR row에서 naive frequency terms는 top-page match 0.958/pass 0.920에 머물렀지만, formula/OCR glue filtering과 page-distinctive anchors를 적용한 `idf_anchor_terms`는 top-page match, answer terms, unsupported refusal, pass rate를 모두 1.000으로 회복했다. 결론은 새 PDF 구조화에서 OCR coverage 다음 병목이 "OCR 텍스트에서 어떤 구조 신호를 믿을지"라는 점이다.
- v103에서 v102의 24-page OCR anchor index를 실제 외부 PDF 웹 앱 기본 인덱스로 승격했다. `fresh_external_pdf_web_app.py`와 `run_fresh_external_pdf_web_app.sh`는 이제 `axiom/data/processed_external_fresh_pdf_v103/fresh_external_pdf_v103_anchor_ocr`를 기본으로 사용하며, 상태 패널은 Atkins를 `ocr_page_anchor`, 24 OCR pages, `idf_anchor_terms`로 표시한다. 첫 run은 실제 anchor(`dycl reaction`)와 unsupported 개인 사실(`Park Geon went to the gym today`)을 섞은 질문을 답해버리는 over-answer 실패를 드러냈고, high-risk missing claim term guard를 추가한 뒤 11-row web-promotion audit이 answerable/top-doc/top-page/answer-terms/unsupported-refusal/citation/pass 모두 1.000으로 통과했다.
- v104에서 v103의 high-risk term guard를 일반적인 assertive-claim decomposition guard로 확장했다. `says/proves/confirms/supports/claims/states`류 질문에서 retrieval anchor는 맞아도 근거에 없는 claim term이 있으면 `refused_unsupported_missing_claim_terms`로 거절한다. high-risk-only baseline은 `moonstone`, `unicorn`, `cryptocurrency`가 섞인 anchored unsupported trap의 75%를 답해버렸지만, v104는 14-row audit에서 answerable/top-doc/top-page/answer-terms/unsupported-refusal/anchored-unsupported-refusal/claim-term-detection/citation/pass를 모두 1.000으로 통과했다. 외부 PDF 웹 앱도 재시작했고 `http://127.0.0.1:7862/`에서 HTTP 200 OK 및 moonstone trap refusal를 확인했다.

## Generated Corpus Counts

Latest local run:

| Strategy | Pages | Chunks | Relations |
| --- | ---: | ---: | ---: |
| page | 890 | 890 | 2714 |
| fixed | 890 | 2256 | 4044 |
| section | 890 | 538 | 2269 |
| solution | 890 | 1583 | 4454 |
| graph_section | 890 | 1583 | 3230 |

## Parser Fix Applied

The first structure run showed table-of-contents/front-matter contamination. The parser now skips front matter before official chapter content starts:

- textbook body starts around extracted page 24,
- solution manual body starts around extracted page 9.

This matters because structure-aware RAG can look artificially good or bad if table-of-contents pages become chunks.

## Smoke Test

`axiom/scripts/run_linear_retrieval_smoke.sh` runs successfully on the initial 15-row keyword evaluation set.

Current result: every strategy gets `15/15` keyword hit rate at top-k 5.

Interpretation: the pipeline is wired correctly, but this eval set is too easy to serve as the final result. The next evaluation set should include harder paraphrases, expected source sections, and distractor/noisy retrieval conditions.

## v1 Retrieval Experiment

`axiom/scripts/run_linear_experiment_v1.sh` has been run locally and on the GPU server.

Result artifacts:

- Local: `axiom/runs/linear_axiom_v1_sparse_retrieval/`
- Server: `axiom/runs/linear_axiom_v1_sparse_retrieval_server/`

Key result:

- `section` is the cleanest index for conceptual textbook QA: source-role MRR 1.000 and top-1 textbook rate 1.000.
- `solution` has the best section MRR at 0.833, but retrieves solution-manual chunks at top-1 for 66.7% of conceptual questions.
- `graph_section` has the best top-1 keyword recall at 0.722, but still retrieves solution-manual chunks at top-1 for 60.0% of conceptual questions.

Interpretation:

- Structure-aware retrieval changes not only recall, but the type of evidence retrieved.
- v2 should use source-aware query routing and hybrid retrieval rather than choosing one universal index.

## v2 Source-Routed Sparse Experiment

`axiom/scripts/run_linear_experiment_v2.sh` has been run locally and on the GPU server.

Result artifacts:

- Local: `axiom/runs/linear_axiom_v2_source_routed_sparse/`
- Server: `axiom/runs/linear_axiom_v2_source_routed_sparse_server/`

Key result:

- Source-role MRR: 1.000.
- Section MRR: 0.887.
- Exercise MRR: 0.328 locally, 0.281 on the server rerun.
- Exercise-query top-1 rate: 0.833 locally, 0.667 on the server rerun.

Interpretation:

- Source routing fixes the v1 source drift problem.
- Exact exercise retrieval remains weak because sparse candidate generation can fail before metadata reranking gets a chance.
- The local/server gap is itself diagnostic: v2 depends on whether the exact exercise chunk appears inside the sparse candidate window.

## v3 Exact-Metadata Routed Sparse Experiment

`axiom/scripts/run_linear_experiment_v3.sh` has been run locally and on the GPU server.

Result artifacts:

- Local: `axiom/runs/linear_axiom_v3_exact_metadata_routed_sparse/`
- Server: `axiom/runs/linear_axiom_v3_exact_metadata_routed_sparse_server/`

Key result:

- Source-role MRR: 1.000.
- Section MRR: 0.887.
- Global Exercise MRR: 0.375.
- Exercise-query MRR: 1.000.
- Exercise-query top-1 rate: 1.000.

Interpretation:

- The global Exercise MRR is capped at 0.375 because only 6 of the 16 eval rows have expected exercise labels.
- On the actual exercise-query subset, deterministic metadata candidate injection fixes the v2 failure: all explicit `Section X Exercise Y` queries retrieve the exact solution chunk at rank 1.
- This validates metadata lookup as a separate retrieval mode rather than treating all queries as sparse or dense similarity search.

## v4 Source-Routed Hybrid Experiment

`axiom/scripts/run_linear_experiment_v4.sh` has been run on the GPU server.

Result artifacts:

- Server: `axiom/runs/linear_axiom_v4_source_routed_hybrid_server/`
- Sweep: `axiom/runs/linear_axiom_v4_sparse65_dense25_server/`, `axiom/runs/linear_axiom_v4_sparse75_dense15_server/`, `axiom/runs/linear_axiom_v4_sparse35_dense55_server/`

Key result on the harder paraphrase/implicit eval set:

| Strategy | Top-k keyword recall | Concept recall | Section MRR | Exercise-query MRR | Exercise-query top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| source-routed sparse | 0.766 | 0.729 | 0.578 | 0.472 | 0.333 |
| source-routed hybrid | 0.906 | 0.958 | 0.693 | 0.617 | 0.500 |

Interpretation:

- Hybrid retrieval is clearly better for paraphrased queries and implicit exercise lookup.
- Dense retrieval improves top-k evidence coverage, especially concept recall.
- Top-1 precision remains imperfect, so v5 should add reranking before generation.

## v5 Hybrid Candidate Reranking Experiment

`axiom/scripts/run_linear_experiment_v5.sh` has been run on the GPU server.

Result artifacts:

- Server: `axiom/runs/linear_axiom_v5_hybrid_reranked_server/`
- Sweep: `axiom/runs/linear_axiom_v5_rerank25_server/`, `axiom/runs/linear_axiom_v5_rerank50_server/`, `axiom/runs/linear_axiom_v5_rerank90_server/`

Key result on the harder paraphrase/implicit eval set:

| Strategy | Top1 keyword recall | Top-k keyword recall | Concept recall | Section MRR | Exercise-query MRR | Exercise-query top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hybrid baseline | 0.578 | 0.906 | 0.958 | 0.661 | 0.617 | 0.500 |
| hybrid + cross-encoder rerank | 0.635 | 0.885 | 0.938 | 0.677 | 0.667 | 0.667 |
| rerank90 | 0.698 | 0.823 | 0.854 | 0.721 | 0.667 | 0.667 |

Interpretation:

- Cross-encoder reranking improves top-1 precision and exercise-query top-1 accuracy.
- It slightly reduces top-k evidence coverage, so the best retrieval mode depends on whether generation needs sharp first evidence or broader context.
- v6 should compare citation-grounded generation under v4 hybrid versus v5 reranked hybrid.

## v6 Citation-Grounded Generation Experiment

`axiom/scripts/run_linear_experiment_v6.sh` has been run on the GPU server.

Result artifacts:

- Server: `axiom/runs/linear_axiom_v6_citation_grounded_generation_server/`
- Initial preserved run: `axiom/runs/linear_axiom_v6_citation_grounded_generation_server_initial/`

Key result on six representative paraphrased/implicit generation questions:

| Condition | Citation coverage | Valid citation rate | Keyword recall | Citation source-role MRR | Cited section rate | Cited exercise rate | Insufficient rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no retrieval | 0.333 | 0.000 | 0.569 | 0.000 | 0.000 | 0.000 | 0.000 |
| v4 hybrid | 0.667 | 0.667 | 0.569 | 0.667 | 0.500 | 0.500 | 0.000 |
| v5 reranked | 0.500 | 0.500 | 0.569 | 0.500 | 0.333 | 0.000 | 0.000 |

Interpretation:

- Retrieval improves citation validity and source grounding, but keyword recall alone does not show the difference.
- v4 hybrid outperforms v5 reranked in generation-grounding metrics, despite v5 having better retrieval top-1 precision. Broader evidence coverage can help generation more than a sharper first-ranked passage.
- Prompt instructions alone do not prevent fake citations: no-retrieval answers still cite nonexistent evidence IDs.
- The small model does not reliably refuse unsupported answers, so v7 should add explicit citation gating and noisy-context stress tests.

## v7 Noisy-Context Citation-Control Experiment

`axiom/scripts/run_linear_experiment_v7.sh` has been run on the GPU server.

Result artifacts:

- Server: `axiom/runs/linear_axiom_v7_noisy_citation_control_server/`

Key result on six answerable rows plus two unsupported rows:

| Condition | Valid grounded answer | Insufficient rate | Unsupported false answer | Fake citation rate | Keyword recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| no retrieval prompt | 0.000 | 0.250 | 0.000 | 0.250 | 0.569 |
| clean prompt | 0.667 | 0.250 | 0.000 | 0.000 | 0.569 |
| same-source noise prompt | 0.500 | 0.000 | 1.000 | 0.000 | 0.458 |
| cross-source noise prompt | 0.500 | 0.125 | 0.500 | 0.000 | 0.347 |
| no retrieval gated | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| clean gated | 0.500 | 0.625 | 0.000 | 0.000 | 0.111 |
| same-source noise gated | 0.667 | 0.500 | 0.000 | 0.000 | 0.056 |
| cross-source noise gated | 0.500 | 0.625 | 0.000 | 0.000 | 0.111 |

Interpretation:

- Prompt-only generation becomes unsafe when plausible distractor chunks are present. Same-source noise produces unsupported false answers for all unsupported rows.
- The citation gate eliminates fake citations and unsupported false answers in this setup.
- The hard gate is too conservative: it over-refuses answerable rows and sharply lowers keyword recall.
- v8 should turn the hard gate into an adaptive gate with citation repair before refusal.

## v8 Adaptive Citation-Gate Experiment

`axiom/scripts/run_linear_experiment_v8.sh` has been run on the GPU server.

Result artifacts:

- Server: `axiom/runs/linear_axiom_v8_adaptive_citation_gate_server/`

Key result on the same six answerable rows plus two unsupported rows:

| Condition | Valid grounded answer | Insufficient rate | Unsupported false answer | Fake citation rate | Keyword recall | Repair attempts | Repair success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean hard | 0.500 | 0.625 | 0.000 | 0.000 | 0.111 | 0.000 | 0.000 |
| clean adaptive | 0.833 | 0.375 | 0.000 | 0.000 | 0.347 | 0.375 | 0.667 |
| same-source noise hard | 0.667 | 0.500 | 0.000 | 0.000 | 0.056 | 0.000 | 0.000 |
| same-source noise adaptive | 0.833 | 0.375 | 0.000 | 0.000 | 0.181 | 0.250 | 0.500 |
| cross-source noise hard | 0.500 | 0.625 | 0.000 | 0.000 | 0.111 | 0.000 | 0.000 |
| cross-source noise adaptive | 0.833 | 0.375 | 0.000 | 0.000 | 0.347 | 0.375 | 0.667 |

Interpretation:

- Adaptive gating keeps the safety gains of v7: unsupported false-answer rate and fake citation rate remain 0.000.
- It reduces over-refusal: clean and cross-source valid grounded answer rate improves from 0.500 to 0.833.
- The repair pass recovers missing-citation cases such as `la_hybrid_001` and `la_hybrid_012`.
- It still does not solve semantic support. The SVD query is still answered as QR with a valid citation, so v9 should add evidence-support verification.

## v9 Evidence-Support Verification Experiment

`axiom/scripts/run_linear_experiment_v9.sh` has been run on the GPU server.

Result artifacts:

- Server: `axiom/runs/linear_axiom_v9_evidence_support_verifier_server/`

Key result on v8 adaptive outputs:

| Condition | Label accuracy | Baseline supported answer | Retry supported answer | Baseline false accept | Baseline false reject | Retry attempts | Retry success | Unsupported false after retry |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean adaptive | 1.000 | 0.167 | 0.500 | 0.000 | 0.000 | 0.625 | 0.400 | 0.000 |
| same-source noise adaptive | 1.000 | 0.167 | 0.167 | 0.000 | 0.000 | 0.625 | 0.000 | 0.000 |
| cross-source noise adaptive | 1.000 | 0.167 | 0.500 | 0.000 | 0.000 | 0.625 | 0.400 | 0.000 |

Interpretation:

- The verifier detects wrong-but-valid citations in the labeled subset, including QR for SVD and basis for span.
- v8's valid-grounded metric was too generous: support-verified baseline answer rate is only 0.167.
- Verifier-guided retry improves clean/cross-source support-verified answer rate to 0.500 while keeping unsupported false answers at 0.000.
- Same-source noise is still difficult, which motivated the v10 evidence-selection experiment.

## v10 Verifier-Aware Evidence-Selection Experiment

`axiom/scripts/run_linear_experiment_v10.sh` has been run on the GPU server.

Result artifacts:

- Server: `axiom/runs/linear_axiom_v10_verifier_aware_evidence_selection_server/`

Key result on v8 adaptive outputs with v9 as the comparison point:

| Condition | Baseline supported answer | V9 retry supported answer | V10 selected-retry supported answer | Selected retry success | Unsupported false after selected retry |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean adaptive | 0.167 | 0.500 | 0.167 | 0.000 | 0.000 |
| same-source noise adaptive | 0.167 | 0.167 | 0.333 | 0.200 | 0.000 |
| cross-source noise adaptive | 0.167 | 0.500 | 0.167 | 0.000 | 0.000 |

Interpretation:

- v10 is a controlled negative result: selecting fewer, verifier-preferred evidence chunks is not automatically better for a small generator.
- It helped the hardest same-source-noise SVD case by selecting SVD sections and avoiding QR distractors.
- It hurt clean/cross-source retries because the small model still produced overly narrow or overclaimed answers from otherwise relevant evidence.
- The main remaining bottleneck is constrained answer generation and citation formatting, not just evidence ranking.
- Safety remained intact: unsupported false-answer rate stayed 0.000.

## v11 Constraint-Aware Retry Experiment

`axiom/scripts/run_linear_experiment_v11.sh` has been run on the GPU server.

Result artifacts:

- Server: `axiom/runs/linear_axiom_v11_constraint_aware_retry_server/`

Key result on the same v8/v9/v10 comparison rows:

| Condition | Baseline supported answer | V9 retry supported answer | V10 selected-retry supported answer | V11 constrained supported answer | Unsupported false after retry |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean adaptive | 0.167 | 0.500 | 0.167 | 0.667 | 0.000 |
| same-source noise adaptive | 0.167 | 0.167 | 0.333 | 1.000 | 0.000 |
| cross-source noise adaptive | 0.167 | 0.500 | 0.167 | 0.667 | 0.000 |

Validation:

- Accepted answerable v11 outputs with malformed final citation lines: 0.
- Citation repair success rate: 1.000 on attempted repairs in this small set.

Interpretation:

- v11 confirms that the v10 bottleneck was generation control, not just evidence selection.
- Intent-specific schemas and anti-confusion rules recover vector-space, SVD, and zero-vector-space cases while preserving unsupported-query safety.
- Same-source noise, the hardest v9 condition, improves from 0.167 support-verified answer rate in v9 and 0.333 in v10 to 1.000 in v11.
- The result should still be reported carefully because the support verifier is lightweight. Some accepted answers, especially kernel/range, deserve stricter human or rule-based audit.

## v12 Strict Support Audit Experiment

`axiom/scripts/run_linear_experiment_v12.sh` has been run locally and on the GPU server.

Result artifacts:

- Server: `axiom/runs/linear_axiom_v12_strict_support_audit_server/`

Key result:

| Condition | V11 lightweight supported | Strict supported | Strict or partial | Downgrade among lightweight | Citation format error | Supported refusal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean adaptive | 0.667 | 0.500 | 0.667 | 0.250 | 0.000 | 1.000 |
| same-source noise adaptive | 1.000 | 0.667 | 1.000 | 0.333 | 0.000 | 1.000 |
| cross-source noise adaptive | 0.667 | 0.500 | 0.667 | 0.250 | 0.000 | 1.000 |

Interpretation:

- v12 confirms that v11's lightweight verifier is somewhat optimistic.
- Strict support drops from v11's 0.667/1.000/0.667 to 0.500/0.667/0.500.
- Strict-or-partial support remains equal to the v11 lightweight rates, so the downgraded answers are useful but not directly enough grounded.
- Citation format and unsupported-query safety are no longer the primary bottlenecks.
- The next bottleneck is broader generalization and stricter mathematical entailment.

## v13 Broader Generation Stress Experiment

`axiom/scripts/run_linear_experiment_v13.sh` has been run on the GPU server.

Result artifacts:

- Server: `axiom/runs/linear_axiom_v13_broader_generation_stress_server/`

Key result:

| Condition | Adaptive lightweight supported | Constrained supported | Legacy supported | New broad supported | Citation format error | Unsupported false | Unsupported refusal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean adaptive | 0.188 | 0.500 | 0.667 | 0.400 | 0.000 | 0.000 | 1.000 |
| same-source noise adaptive | 0.188 | 0.688 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| cross-source noise adaptive | 0.188 | 0.500 | 0.667 | 0.400 | 0.000 | 0.000 | 1.000 |

Interpretation:

- v13 tests generalization beyond the six-row hand-audited subset.
- The control stack still improves over adaptive generation alone, but new broad rows are harder: 0.400/0.500/0.400 support versus 0.667/1.000/0.667 on legacy rows.
- Unsupported-query safety and citation formatting remain strong.
- The main failures are concept-specific: subspace, linear independence, eigenvectors, Gram-Schmidt, and some exact solution rows.
- Same-source noise sometimes improves results because same-source distractors act like accidental concept expansion. This should be treated as a signal for better graph/context expansion, not as evidence that noise is good.

## v14 Targeted Broad Retry Experiment

`axiom/scripts/run_linear_experiment_v14.sh` has been run on the GPU server.

Result artifacts:

- Server copy: `axiom/runs/linear_axiom_v14_targeted_broad_retry_server/`

Key result:

| Condition | V13 lightweight | V13 targeted audit | V14 targeted | Legacy V14 | New broad V14 | Citation error | Unsupported false | Unsupported refusal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean adaptive | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| same-source noise adaptive | 0.688 | 0.625 | 0.938 | 0.833 | 1.000 | 0.000 | 0.000 | 1.000 |
| cross-source noise adaptive | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |

Interpretation:

- v14 confirms that v13's broad failures were mostly targeted evidence/control failures rather than unsalvageable model failures.
- Direct-definition evidence routing recovers subspace, linear independence, eigenvector, Gram-Schmidt, field-cancellation, and exact exercise failures.
- New-broad rows reach 1.000 support in all three conditions.
- The remaining failure is `la_hybrid_006` in same-source noise: the model paraphrases kernel/range without naming the required terms.
- This is a rule-aware result. It should be presented as a structured-RAG/control intervention, not as a generic fully automatic RAG solution.

## v15 Holdout Robustness

`axiom/scripts/run_linear_experiment_v15.sh` has been run on the GPU server after generating holdout retrieval results with the v4 hybrid retriever.

Result artifacts:

- Retrieval server copy: `axiom/runs/linear_axiom_v15_holdout_hybrid_retrieval_server/`
- Generation server copy: `axiom/runs/linear_axiom_v15_holdout_generation_server/`

Retrieval key result:

| Strategy | Top1 keyword recall | Top-k keyword recall | Concept recall | Section MRR | Source-role MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| source-routed sparse + exact metadata | 0.479 | 0.615 | 0.250 | 0.562 | 1.000 |
| source-routed hybrid + exact metadata | 0.656 | 0.875 | 0.250 | 0.750 | 1.000 |

Generation key result:

| Condition | Adaptive targeted audit | V15 targeted | Citation error | Unsupported false | Unsupported refusal |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean adaptive | 0.375 | 0.750 | 0.000 | 0.000 | 1.000 |
| same-source noise adaptive | 0.250 | 0.750 | 0.000 | 0.000 | 1.000 |
| cross-source noise adaptive | 0.375 | 0.750 | 0.000 | 0.000 | 1.000 |

Interpretation:

- v15 confirms partial holdout generalization: v14-style targeted control doubles support over the adaptive targeted audit in clean/cross-source settings, but it does not reach v14's near-perfect score on new concepts.
- Exercise-solution holdout rows reach 1.000 support in all conditions.
- Conceptual holdout rows reach 0.667 support in all conditions.
- The two recurring failures are `la_v15_holdout_003` diagonalization and `la_v15_holdout_006` spectral theorem. Both failures are strict-support failures over theorem/definition evidence, not unsupported-query safety failures.
- Unsupported traps remain safe: unsupported false-answer rate is 0.000 and unsupported refusal is 1.000.

## v16 Graph Metadata Retrieval

`axiom/scripts/run_linear_experiment_v16.sh` has been run on the GPU server.

Result artifacts:

- Default holdout run: `axiom/runs/linear_axiom_v16_graph_metadata_retrieval_server/`
- Strong holdout run: `axiom/runs/linear_axiom_v16_graph_metadata_retrieval_strong_server/`
- Strong original hybrid-eval run: `axiom/runs/linear_axiom_v16_graph_metadata_retrieval_strong_hybrid_eval_server/`

Key result:

| Eval set | Strategy | Top1 keyword recall | Top-k keyword recall | Concept recall | Section MRR | Source-role MRR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v15 holdout | v4 hybrid exact metadata | 0.656 | 0.875 | 0.250 | 0.750 | 1.000 |
| v15 holdout | v16 graph metadata, strong | 0.865 | 1.000 | 0.375 | 0.938 | 1.000 |
| original hybrid eval | v4 hybrid exact metadata | 0.620 | 0.906 | 0.958 | 0.677 | 1.000 |
| original hybrid eval | v16 graph metadata, strong | 0.729 | 0.906 | 0.958 | 0.747 | 1.000 |

Interpretation:

- v16 uses graph/section-title/query-concept metadata as a scoring feature rather than appending graph text into chunks.
- It recovers the v15 diagonalization retrieval failure: `la_v15_holdout_003` moves from section 3.6.2 to section 4.6.
- The gain mostly comes from salient direct concept and section-title metadata, not from graph-neighbor expansion.
- One original hybrid row (`la_hybrid_006`) degrades in section RR, so the final report should frame graph metadata as an adaptive feature rather than a universal boost.

## v17 Graph Metadata Generation

`axiom/scripts/run_linear_experiment_v17.sh` has been run on the GPU server.

Result artifacts:

- Server copy: `axiom/runs/linear_axiom_v17_graph_metadata_generation_server/`

Key result:

| Condition | V15 targeted | V17 targeted | Citation error | Unsupported false | Unsupported refusal |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean adaptive | 0.750 | 0.750 | 0.000 | 0.000 | 1.000 |
| same-source noise adaptive | 0.750 | 0.875 | 0.000 | 0.000 | 1.000 |
| cross-source noise adaptive | 0.750 | 0.750 | 0.000 | 0.000 | 1.000 |

Interpretation:

- v17 shows that retrieval repair does not automatically imply generation repair.
- The diagonalization row still fails even though v16 retrieval recovered section 4.6. The targeted selector chose section 4.6 theorem/exercise-adjacent chunks rather than the cleanest definition-like evidence.
- The spectral theorem row succeeds only in the same-source-noise condition.
- The next bottleneck is direct theorem/definition evidence selection inside the retrieved section.

## v18 Statement-Aware Evidence Selection

`axiom/scripts/run_linear_experiment_v18.sh` has been run on the GPU server.

Result artifacts:

- Server copy: `axiom/runs/linear_axiom_v18_statement_aware_generation_server/`

Key result:

| Condition | V17 targeted | V18 targeted | Citation error | Unsupported false | Unsupported refusal |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean adaptive | 0.750 | 1.000 | 0.000 | 0.000 | 1.000 |
| same-source noise adaptive | 0.875 | 1.000 | 0.000 | 0.000 | 1.000 |
| cross-source noise adaptive | 0.750 | 1.000 | 0.000 | 0.000 | 1.000 |

Interpretation:

- v18 adds concept-aware statement selection for diagonalization and spectral theorem.
- `la_v15_holdout_003` now selects the direct section 4.6 definition chunk instead of an exercise/proof-adjacent chunk.
- `la_v15_holdout_006` now selects the section 7.1 spectral-theorem statement chunk instead of proof context.
- This closes the holdout generation gap without increasing unsupported false answers, but the result should be framed as failure-analysis-driven control rather than universal generalization.

## v19 Unseen Holdout

`axiom/scripts/run_linear_experiment_v19_retrieval.sh` and `axiom/scripts/run_linear_experiment_v19_generation.sh` have been run on the GPU server.

Result artifacts:

- Retrieval: `axiom/runs/linear_axiom_v19_unseen_holdout_retrieval_server/`
- Graph-metadata generation: `axiom/runs/linear_axiom_v19_unseen_holdout_generation_server/`
- Baseline-retrieval generation: `axiom/runs/linear_axiom_v19_unseen_holdout_generation_baseline_retrieval_server/`

Retrieval key result:

| Strategy | Top1 keyword recall | Top-k keyword recall | Concept recall | Section MRR | Source-role MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline hybrid exact metadata | 0.551 | 0.808 | 0.333 | 0.694 | 1.000 |
| graph metadata exact metadata | 0.535 | 0.808 | 0.333 | 0.653 | 1.000 |

Generation key result:

| Evidence | Targeted | Conceptual | Exercise solution | Citation error | Unsupported false | Unsupported refusal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| graph metadata | 0.917 | 0.889 | 1.000 | 0.000/0.083/0.000 | 0.000 | 1.000 |
| baseline hybrid | 0.917 | 0.889 | 1.000 | 0.000 | 0.000 | 1.000 |

Interpretation:

- v19 validates that v18's pattern transfers beyond the exact v17 failures, but not perfectly.
- The only recurring failure is `la_v19_holdout_001` normal equations. The right section 1.2 chunk is present, but the answer/verifier pair fails to consistently name and support the normal-equation statement.
- Strong graph metadata is not universally better: it underperforms baseline hybrid on v19 section MRR and adds a same-source citation-format error in generation.
- v20/v20b follows this boundary: prompt-only normal-equations rules are not enough, but verifier-triggered concept repair recovers the row without increasing citation or unsupported-answer errors.

## v20/v20b Normal-Equations Concept Repair

`axiom/scripts/run_linear_experiment_v20_generation.sh` has been run on the GPU server.

Result artifacts:

- Prompt-rule-only baseline hybrid: `axiom/runs/linear_axiom_v20_normal_equations_generation_server/`
- Concept-repair baseline hybrid: `axiom/runs/linear_axiom_v20b_normal_equations_concept_repair_generation_server/`
- Concept-repair graph metadata: `axiom/runs/linear_axiom_v20b_normal_equations_concept_repair_generation_graph_retrieval_server/`

Key result:

| Evidence | Condition | Targeted | Citation error | Unsupported false | Unsupported refusal |
| --- | --- | ---: | ---: | ---: | ---: |
| v20 prompt-only baseline | clean adaptive | 0.917 | 0.000 | 0.000 | 1.000 |
| v20 prompt-only baseline | same-source noise adaptive | 1.000 | 0.000 | 0.000 | 1.000 |
| v20 prompt-only baseline | cross-source noise adaptive | 0.917 | 0.000 | 0.000 | 1.000 |
| v20b concept-repair baseline | clean adaptive | 1.000 | 0.000 | 0.000 | 1.000 |
| v20b concept-repair baseline | same-source noise adaptive | 1.000 | 0.000 | 0.000 | 1.000 |
| v20b concept-repair baseline | cross-source noise adaptive | 1.000 | 0.000 | 0.000 | 1.000 |
| v20b concept-repair graph | clean adaptive | 1.000 | 0.000 | 0.000 | 1.000 |
| v20b concept-repair graph | same-source noise adaptive | 1.000 | 0.000 | 0.000 | 1.000 |
| v20b concept-repair graph | cross-source noise adaptive | 1.000 | 0.000 | 0.000 | 1.000 |

Interpretation:

- Prompt-only concept rules are not enough. Clean/cross-source normal-equations answers still drift to residual orthogonality without naming the normal equations.
- A verifier-triggered concept repair recovers the row only when selected evidence directly supports the normal-equations statement and the raw answer already mentions least-squares/residual/orthogonality context.
- Formula normalization matters: graph same-source output used LaTeX-ish `\text{A}^T \text{A} \text{x} = \text{A}^T \text{b}`, which had to be normalized before the verifier could recognize support.
- The accepted-without-retry path now rechecks citations against the final selected evidence and repairs outdated evidence IDs when needed.
- The next validation should be human audit or a larger unseen holdout, not more one-off concept patches.

## v21 Unseen Holdout Re-validation

`axiom/scripts/run_linear_experiment_v21_retrieval.sh` and `axiom/scripts/run_linear_experiment_v21_generation.sh` have been run.

Run artifacts:

- Retrieval: `axiom/runs/linear_axiom_v21_unseen_holdout_retrieval/`
- Generation: `axiom/runs/linear_axiom_v21_unseen_holdout_generation/`

Key result:

- Retrieval (graph-metadata enabled with concept/section/neighbor scoring) on the v21 unseen holdout:
  - `source_routed_hybrid_exact_metadata` and `source_routed_hybrid_graph_metadata_exact_metadata` show the same top-k keyword recall (0.808), source-role MRR (1.000), and exercise MRR (0.250) as v19.
  - Section MRR is 0.694 for baseline exact metadata and 0.653 for graph metadata, again showing graph routing is not universally better.
- Generation with graph-metadata evidence:
  - Targeted support is 1.000 in `clean_adaptive`, `same_source_noise_adaptive`, and `cross_source_noise_adaptive`.
  - Citation error is 0.000, unsupported false-answer rate is 0.000, unsupported refusal rate is 1.000.
  - No fail rows were left among answerable questions; several rows were fixed via targeted retry, concept repair, and citation repair.

Interpretation:

- v21 confirms the v20b conclusion that the control stack (targeted selector + verifier + adaptive retry/repair + citation audit) generalizes to a new unseen split with the same small-model safety properties.
- The same boundary signal remains: graph metadata can improve some cases but should stay adaptive because it can shift ranking away from exact section labels.

## v22-3 Validation Threshold Re-check

`axiom/scripts/run_linear_experiment_v22_3.sh` has been added and executed with evaluation set `linear_algebra_v19_unseen_holdout_retrieval_v0.jsonl`.

Run artifacts:

- `axiom/runs/linear_axiom_v22_3_adaptive_graph_routing_threshold_validation_1_0`
- `axiom/runs/linear_axiom_v22_3_adaptive_graph_routing_threshold_validation_0_8`
- `axiom/runs/linear_axiom_v22_3_adaptive_graph_routing_threshold_validation_0_5`
- `axiom/runs/linear_axiom_v22_3_adaptive_graph_routing_threshold_validation_0_2`
- `axiom/runs/linear_axiom_v22_3_adaptive_graph_routing_threshold_validation_0_0`

Key result:

- Both strategies show identical aggregate retrieval quality across thresholds: Top1 0.551, Top-k 0.808, Concept 0.333.
- graph enable pattern is monotonic with threshold: `1.0`/`0.8` = 3/12, `0.5`/`0.2` = 1/12, `0.0` = 0/12.
- Top-score change rows:
  - `1.0`, `0.8`: `la_v19_holdout_002`, `la_v19_holdout_003`, `la_v19_holdout_005`
  - `0.5`, `0.2`, `0.0`: `la_v19_holdout_002`, `la_v19_holdout_005`
- Section ranking remains stable while score scaling shifts for selected rows.

## v22-4 Adaptive Graph Policy Selection

`axiom/scripts/run_linear_experiment_v22_4.sh` has been added and executed.

Run artifact:

- `axiom/runs/linear_axiom_v22_4_adaptive_graph_policy_selection/`

Key result:

- v20 unseen and v19 validation threshold sweeps were aggregated.
- All thresholds preserved Top1, Top-k, Concept recall, and Section MRR relative to baseline.
- No top-chunk or top-section flips occurred in either split.
- The selected default policy is `moderate_adaptive_graph` with `graph_confidence_threshold=0.5`.
- Operating modes:
  - `0.0`: strict/cost-control mode.
  - `0.5`: default adaptive graph mode.
  - `0.8`/`1.0`: broad-recall exploration mode.

Interpretation:

- The graph feature should remain adaptive, not always-on.
- The report can state a concrete operating decision instead of leaving threshold tuning as an open end.

## v23 Human-Audit Snapshot

`axiom/scripts/run_linear_experiment_v23.sh` has been added and executed.

Run artifact:

- `axiom/runs/linear_axiom_v23_human_audit_snapshot/`

Key result:

- Candidate rows: 96 from v20b baseline and v21 revalidation.
- Sample rows: 30.
- PASS: 30, PASS_WITH_ISSUE: 0, FAIL: 0.
- The sample covers conceptual questions, exercise-solution questions, and unsupported-query refusals under `clean_adaptive`.

Interpretation:

- This does not replace a professor-level qualitative review, but it gives the final report a concrete audit snapshot beyond automated verifier metrics.

## v24 Final Consistency Check

`axiom/scripts/run_linear_experiment_v24.sh` has been added and executed.

Run artifact:

- `axiom/runs/linear_axiom_v24_final_consistency_check/`

Key result:

- Required runs checked in the original v24 snapshot: 35.
- Required runs checked in the latest 2026-06-21 rerun: 106.
- Run failures: 0.
- Required docs checked in the original v24 snapshot: 9.
- Required docs checked in the latest 2026-06-21 rerun: 131.
- Doc failures: 0.
- Captured key metrics:
  - v21 targeted support: 1.000 in all adaptive conditions.
  - v21 citation error: 0.000.
  - v21 unsupported false-answer rate: 0.000.
  - v21 unsupported refusal: 1.000.
  - v22 default adaptive graph threshold: 0.5.
  - v23 audit PASS: 30/30.

## v25 Oracle-vs-Blind Metadata Ablation

`axiom/scripts/run_linear_experiment_v25.sh` has been added and executed.

Run artifact:

- `axiom/runs/linear_axiom_v25_oracle_blind_metadata_ablation/`

Key result:

| Mode | Answerable | Evidence-package support | Proxy answer support | Unsupported refusal |
| --- | ---: | ---: | ---: | ---: |
| oracle | 72 | 1.000 | 1.000 | 1.000 |
| blind | 72 | 0.833 | 0.736 | 1.000 |

Interpretation:

- This is the main bottleneck result after the previously high v20b/v21 numbers.
- Removing gold expected metadata from runtime evidence selection exposes a real query-only targeting gap.
- The repeated blind failures are `normal matrix` and `minimal polynomial`.
- Safety remains intact; unsupported refusal is still 1.000.

## v26 Selective Query-Metadata Recovery

`axiom/scripts/run_linear_experiment_v26.sh` has been added and executed.

Run artifact:

- `axiom/runs/linear_axiom_v26_selective_query_metadata_recovery/`

Key result:

| Mode | Answerable | Evidence-package support | Proxy answer support | Unsupported refusal |
| --- | ---: | ---: | ---: | ---: |
| blind | 72 | 0.833 | 0.736 | 1.000 |
| selective query | 72 | 1.000 | 0.903 | 1.000 |

Interpretation:

- Query-derived hints for only the observed failure patterns recover the evidence package fully.
- Applying metadata broadly is risky; selective routing is the useful control point.
- This gives the final report a stronger research arc: identify oracle leakage/brittleness, then recover it with a smaller, auditable routing patch.

## v30-v34 Fresh Holdout Registry Generalization

New artifacts:

- `axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_retrieval_v0.jsonl`
- `axiom/data/eval_sets/linear_algebra_v30_fresh_holdout_unsupported_v0.jsonl`
- `axiom/src/axiom/frozen_query_holdout_generation_experiment.py`
- `axiom/runs/linear_axiom_v30_fresh_holdout_retrieval/`
- `axiom/runs/linear_axiom_v30_frozen_refined_query_fresh_holdout/`
- `axiom/runs/linear_axiom_v31_fresh_holdout_parser_ablation/`
- `axiom/runs/linear_axiom_v32_registry_query_fresh_holdout_recovery/`
- `axiom/runs/linear_axiom_v33_disambiguated_registry_fresh_holdout/`
- `axiom/runs/linear_axiom_v34_unicode_formula_normalized_registry/`

Key result:

| Run | Mode/context | Evidence support | Final generation | Unsupported refusal |
| --- | --- | ---: | ---: | ---: |
| v30 | refined, clean/noise | 0.600 | 0.550 | 1.000 |
| v31 | blind, clean | 0.550 | 0.450 | 1.000 |
| v31 | refined, clean | 0.600 | 0.550 | 1.000 |
| v32 | registry, clean | 0.800 | 0.750 | 1.000 |
| v33 | disambiguated registry, clean/noise | 0.950 | 0.950 | 1.000 |
| v34 | unicode-formula-normalized registry, clean/noise | 1.000 | 1.000 | 1.000 |

Interpretation:

- v30/v31 found the missing bottleneck the project needed: query-derived parser coverage did not generalize to new concepts.
- v32 recovered coverage with a broader query registry, but also exposed overmatching from background words.
- v33 fixed registry overmatching and restored conceptual rows to 16/16.
- v34 fixed a PDF formula-normalization miss (`XDX−1` vs `XDX^{-1}`/`XDX-1`) and reached 20/20 answerable support plus 6/6 unsupported refusals across clean and noisy contexts.
- This should be presented as a bottleneck-and-repair sequence, not as a magical always-successful pipeline.

## v35-v39 Upstage-Oriented Local Extension

New artifacts:

- `axiom/src/axiom/document_parse_benchmark_experiment.py`
- `axiom/src/axiom/auto_registry_experiment.py`
- `axiom/scripts/run_linear_experiment_v35.sh`
- `axiom/scripts/run_linear_experiment_v36.sh`
- `axiom/scripts/run_linear_experiment_v37.sh`
- `axiom/scripts/run_linear_experiment_v38_model_comparison.sh`
- `axiom/scripts/run_linear_experiment_v39.sh`
- `axiom/data/eval_sets/linear_algebra_v37_multilingual_retrieval_v0.jsonl`
- `axiom/data/eval_sets/linear_algebra_v37_multilingual_unsupported_v0.jsonl`

Key result:

| Run | Question | Main result |
| --- | --- | --- |
| v35 | Does parser structure matter in a Document Parse-style benchmark? | Page/fixed full support 0.000; solution/graph-section full support 0.500 with role/section/exercise/concept all 1.000 except keyword 0.500. |
| v36 | Can the manual registry be automatically induced? | Auto registry evidence support 0.300 vs manual registry 1.000. |
| v37 | Do Korean/mixed-language aliases help? | Localized registry raises evidence support from 0.667 to 1.000; Qwen2.5-1.5B final generation rises from 0.333 to 0.750. |
| v38 | Does model scale matter after retrieval is fixed? | Qwen2.5-0.5B final 0.400 vs Qwen2.5-1.5B final 0.950 on English fresh holdout. |
| v39 | What are local ops metrics? | 0.5B clean avg latency 3.15s, p95 6.46s; noisy contexts increase latency and context size. |
| v44 | Do real free PDF parsers preserve mathematical document structure? | PyMuPDF works, but strict parsing makes `pypdf`/Poppler lose all solution-exercise chunks because headings are inline. |
| v45 | Can parser-robust heading recovery fix that real parser bottleneck? | Inline section-heading recovery restores `pypdf`/Poppler exercise anchors to 1.000 and matches PyMuPDF full support 0.531. |
| v46 | After parser recovery, what bottleneck remains? | Parser adapters align after inline recovery; seeded English registry gets EN 1.000 but KO 0.667, while localized registry reaches 1.000/1.000. |
| v51 | Can free parsers recover line/block structure before RAG? | Inline heading detection fixes pypdf/Poppler section/exercise F1, but formula target recall remains 0.333-0.556. |
| v52 | Can formula/OCR normalization recover parser notation drift? | Formula aliases recover global/section target recall from 0.333/0.231 to 1.000/1.000 across all three parsers, with guarded compact matching. |
| v53 | Does formula normalization improve actual web evidence selection? | Guarded current+formula reranking lifts top-1 support/formula from 0.931/0.793 to 1.000/1.000 while preserving unsupported false evidence 0.000. |

Interpretation:

- The strongest new bottleneck is automated structure induction. Manual/audited registry routing works, but the naive auto registry is not reliable enough.
- Korean localization has two separate layers: query/evidence routing and answer generation. The former is fixed by localized aliases; the latter still needs a stronger model or better bilingual answer constraints.
- This extension should be framed as an Upstage-relevant prototype, not as an Upstage-level system. It touches Document Parse-style structure, local model comparison, local-language RAG, and operational metrics, but it intentionally excludes paid external API benchmarking.

## v42 Parser/OCR Structure Benchmark

New artifacts:

- `axiom/src/axiom/parser_ocr_structure_benchmark_experiment.py`
- `axiom/scripts/run_linear_experiment_v42.sh`
- `axiom/runs/linear_axiom_v42_parser_ocr_structure_benchmark/`

Key result:

| Variant | Sections | Exercises | Section anchors | Exercise anchors | Full support | Concept | Keyword |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| page_baseline | 0 | 0 | 0.000 | 0.000 | 0.000 | 1.000 | 0.531 |
| clean | 259 | 868 | 1.000 | 1.000 | 0.531 | 1.000 | 0.531 |
| production_graph_section | 259 | 868 | 1.000 | 1.000 | 0.531 | 1.000 | 0.531 |
| ocr_light_raw | 1 | 0 | 0.000 | 0.000 | 0.000 | 1.000 | 0.531 |
| ocr_light_normalized | 259 | 864 | 1.000 | 1.000 | 0.531 | 1.000 | 0.531 |
| ocr_heavy_raw | 1 | 0 | 0.000 | 0.000 | 0.000 | 0.562 | 0.125 |
| ocr_heavy_normalized | 259 | 864 | 1.000 | 1.000 | 0.531 | 1.000 | 0.531 |

Interpretation:

- Page-level chunks still contain many concepts, but they cannot support grounded citation behavior because they have no section or exercise anchors.
- OCR-like spacing and symbol corruption can destroy mathematical document structure before retrieval or generation begins.
- Normalization of section labels, exercise numbering, formula variants, concept confusions, and Unicode title/path strings is now a first-class part of the document-understanding pipeline.
- The remaining failure ceiling is formula/keyword exactness and automatic registry induction, not section/exercise boundary recovery.

## v43 Parser-Assisted Registry Induction

New artifacts:

- `axiom/src/axiom/parser_assisted_registry_experiment.py`
- `axiom/scripts/run_linear_experiment_v43.sh`
- `axiom/runs/linear_axiom_v43_parser_assisted_registry/`

Key result:

| Mode | Runtime concept coverage | Evidence support | Unsupported empty selection |
| --- | ---: | ---: | ---: |
| blind | 0.000 | 0.000 | 1.000 |
| naive_auto_registry | 0.600 | 0.300 | 1.000 |
| parser_phrase_registry | 0.750 | 0.500 | 1.000 |
| seeded_parser_induced | 1.000 | 0.950 | 1.000 |
| seeded_parser_validated | 1.000 | 1.000 | 1.000 |
| manual_registry_query | 1.000 | 1.000 | 1.000 |

Interpretation:

- Parser-only phrase induction improves over v36 but still fails on query-to-concept mapping.
- Once query aliases map to canonical concepts, parser-induced section/evidence locations recover nearly all answerable rows.
- The single induced-location miss is `normal equations`, where the corpus contains multiple legitimate related sections and the gold row expects the original derivation in Section `1.2`.
- Parser-validated section priors recover that last ambiguity, matching the manual registry without copying row-level gold metadata.
- The next bottleneck is alias induction and section disambiguation under real parser/OCR outputs.

## v44 Real Parser Adapter Benchmark

New artifacts:

- `axiom/src/axiom/real_parser_adapter_benchmark_experiment.py`
- `axiom/scripts/run_linear_experiment_v44.sh`
- `axiom/runs/linear_axiom_v44_real_parser_adapter_benchmark/`

Key result:

| Adapter | Mode | Sections | Exercises | Section anchors | Exercise anchors | Full support |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pymupdf | strict | 259 | 868 | 1.000 | 1.000 | 0.531 |
| pypdf | strict | 168 | 0 | 0.789 | 0.000 | 0.406 |
| poppler_layout | strict | 171 | 0 | 0.789 | 0.000 | 0.406 |

Interpretation:

- The real bottleneck was not missing text. It was a parser-layout mismatch in solution section headings.
- `pypdf` and Poppler emitted headings such as `2.1 Fields`, while the existing solution parser expected `2.1` and `Fields` as separate lines.
- Because the parser never entered a known section state, exercise labels were ignored and solution-manual evidence disappeared.

## v45 Parser-Robust Solution Heading Recovery

New artifacts:

- `axiom/src/axiom/linear_structuring.py`
- `axiom/scripts/run_linear_experiment_v45.sh`
- `axiom/runs/linear_axiom_v45_parser_robust_solution_heading_recovery/`

Key result:

| Adapter | Mode | Sections | Exercises | Section anchors | Exercise anchors | Full support |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| pymupdf | inline | 259 | 868 | 1.000 | 1.000 | 0.531 |
| pypdf | inline | 233 | 810 | 1.000 | 1.000 | 0.531 |
| poppler_layout | inline | 236 | 808 | 1.000 | 1.000 | 0.531 |

Interpretation:

- Accepting inline solution headings recovers the parser-dependent structure loss without changing the model or retrieval stack.
- The result supports the revised project claim: mathematical RAG quality is bottlenecked by document-structure induction and normalization before generation.
- The remaining failure ceiling is now shared across parser adapters, so the next experiments should focus on alias induction, formula/keyword normalization, and ambiguous section disambiguation.

## v46 Real Parser Registry Stress

New artifacts:

- `axiom/src/axiom/real_parser_registry_stress_experiment.py`
- `axiom/scripts/run_linear_experiment_v46.sh`
- `axiom/runs/linear_axiom_v46_real_parser_registry_stress/`

Key result:

| Adapter | Heading | Mode | Exercises | Evidence support | English | Korean/mixed | Unsupported empty |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| pymupdf | strict | parser_phrase_registry | 868 | 0.438 | 0.500 | 0.333 | 1.000 |
| pymupdf | strict | seeded_parser_validated | 868 | 0.875 | 1.000 | 0.667 | 1.000 |
| pymupdf | strict | localized_registry_query | 868 | 1.000 | 1.000 | 1.000 | 1.000 |
| pypdf | strict | localized_registry_query | 0 | 0.812 | 0.800 | 0.833 | 1.000 |
| pypdf | inline | localized_registry_query | 810 | 1.000 | 1.000 | 1.000 | 1.000 |
| poppler_layout | strict | localized_registry_query | 0 | 0.812 | 0.800 | 0.833 | 1.000 |
| poppler_layout | inline | localized_registry_query | 808 | 1.000 | 1.000 | 1.000 | 1.000 |

Interpretation:

- v46 confirms that the v45 parser-heading repair matters downstream, not only in an isolated structure metric.
- After inline recovery, PyMuPDF, pypdf, and Poppler show the same evidence-support pattern, so the remaining bottleneck is not parser choice.
- Parser-only phrase induction is still weak. Seeded parser validation solves English fresh holdout but leaves Korean/mixed queries at 0.667.
- The next useful system contribution is automatic bilingual/localized alias induction that can approach the audited `localized_registry_query` upper bound without hand-written query aliases.

## Next Steps

1. Latest submission-pack consistency after v63 passes with 63 required runs, 0 run failures, 31 required docs/artifacts, and 0 doc failures.
2. Use v59 as the current production web default: the guarded caption/table metadata root is now the normal app path, not only an experimental variant.
3. Keep Upstage Document Parse/Solar and external model API benchmarking as optional future work only, because those APIs require paid usage or sponsored credits.
4. Treat v63 as evidence that exercise-anchor repair should happen before generic model labeling; next, integrate header-suppression repair into the guarded processed root and rerun broad/demo/trap web audits.
5. Frame the report around one central claim: reliable small-model mathematical PDF RAG depends on automatic document structure induction plus verifier/web-safety gates, not on vector search or generation alone.
