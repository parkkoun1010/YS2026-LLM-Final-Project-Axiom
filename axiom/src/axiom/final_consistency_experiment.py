from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from axiom.io import write_jsonl


REQUIRED_RUNS = [
    "linear_axiom_v1_sparse_retrieval",
    "linear_axiom_v2_source_routed_sparse",
    "linear_axiom_v3_exact_metadata_routed_sparse",
    "linear_axiom_v4_source_routed_hybrid_server",
    "linear_axiom_v5_hybrid_reranked_server",
    "linear_axiom_v6_citation_grounded_generation_server",
    "linear_axiom_v7_noisy_citation_control_server",
    "linear_axiom_v8_adaptive_citation_gate_server",
    "linear_axiom_v9_evidence_support_verifier_server",
    "linear_axiom_v10_verifier_aware_evidence_selection_server",
    "linear_axiom_v11_constraint_aware_retry_server",
    "linear_axiom_v12_strict_support_audit_server",
    "linear_axiom_v13_broader_generation_stress_server",
    "linear_axiom_v14_targeted_broad_retry_server",
    "linear_axiom_v15_holdout_generation_server",
    "linear_axiom_v16_graph_metadata_retrieval_strong_server",
    "linear_axiom_v17_graph_metadata_generation_server",
    "linear_axiom_v18_statement_aware_generation_server",
    "linear_axiom_v19_unseen_holdout_generation_server",
    "linear_axiom_v20b_normal_equations_concept_repair_generation_server",
    "linear_axiom_v21_unseen_holdout_generation",
    "linear_axiom_v22_1_adaptive_graph_routing_retrieval",
    "linear_axiom_v22_4_adaptive_graph_policy_selection",
    "linear_axiom_v23_human_audit_snapshot",
    "linear_axiom_v25_oracle_blind_metadata_ablation",
    "linear_axiom_v26_selective_query_metadata_recovery",
    "linear_axiom_v27_selective_query_generation_recovery",
    "linear_axiom_v28_expanded_query_generation_recovery",
    "linear_axiom_v29_refined_query_generation_recovery",
    "linear_axiom_v30_fresh_holdout_retrieval",
    "linear_axiom_v30_frozen_refined_query_fresh_holdout",
    "linear_axiom_v31_fresh_holdout_parser_ablation",
    "linear_axiom_v32_registry_query_fresh_holdout_recovery",
    "linear_axiom_v33_disambiguated_registry_fresh_holdout",
    "linear_axiom_v34_unicode_formula_normalized_registry",
    "linear_axiom_v35_document_parse_style_benchmark",
    "linear_axiom_v36_auto_registry_benchmark",
    "linear_axiom_v37_multilingual_registry_query_local_0_5b",
    "linear_axiom_v37_multilingual_registry_query_local_1_5b",
    "linear_axiom_v38_model_comparison_local/Qwen__Qwen2.5-0.5B-Instruct",
    "linear_axiom_v38_model_comparison_local/Qwen__Qwen2.5-1.5B-Instruct",
    "linear_axiom_v39_operational_timed_registry_local_0_5b",
    "linear_axiom_v42_parser_ocr_structure_benchmark",
    "linear_axiom_v43_parser_assisted_registry",
    "linear_axiom_v44_real_parser_adapter_benchmark",
    "linear_axiom_v45_parser_robust_solution_heading_recovery",
    "linear_axiom_v46_real_parser_registry_stress",
    "linear_axiom_v47_localized_alias_induction",
    "linear_axiom_v48_fresh_localized_alias_holdout",
    "linear_axiom_v49_web_qa_evaluation",
    "linear_axiom_v51_automatic_layout_structure_benchmark",
    "linear_axiom_v52_formula_ocr_normalization",
    "linear_axiom_v53_formula_evidence_path",
    "linear_axiom_v54_broad_web_top1_audit",
    "linear_axiom_v55_web_user_audit",
    "linear_axiom_v56_web_ui_e2e_audit",
    "linear_axiom_v57_caption_table_structure_benchmark",
    "linear_axiom_v58_guarded_metadata_suppression",
    "linear_axiom_v59_production_guarded_web_default",
    "linear_axiom_v60_local_model_structure_induction",
    "linear_axiom_v61_context_window_structure_proposal",
    "linear_axiom_v62_distilled_parser_features",
    "linear_axiom_v63_exercise_anchor_repair",
    "linear_axiom_v64_exercise_anchor_guarded_root",
    "linear_axiom_v65_production_exercise_anchor_default",
    "linear_axiom_v66_web_presentation_audit",
    "linear_axiom_v67_web_answer_focus_audit",
    "linear_axiom_v68_natural_web_query_audit",
    "linear_axiom_v69_semantic_block_web_audit",
    "linear_axiom_v70_cross_parser_semantic_registry",
    "linear_axiom_v71_semantic_marker_ocr_robustness",
    "linear_axiom_v72_semantic_number_ocr_robustness",
    "linear_axiom_v73_semantic_number_ocr_precision_guard",
    "linear_axiom_v74_web_semantic_ocr_query_normalization",
    "linear_axiom_v75_semantic_combined_ocr_robustness",
    "linear_axiom_v76_selective_semantic_ocr_guard",
    "linear_axiom_v77_semantic_anchor_context_guard",
    "linear_axiom_v78_anchor_guard_regression_v69",
    "linear_axiom_v78_anchor_guard_regression_v74",
    "linear_axiom_v78_web_semantic_anchor_guard_regression",
    "linear_axiom_v79_anchor_guard_broad_web_regression_v68",
    "linear_axiom_v80_unified_ocr_structure_surface_audit",
    "linear_axiom_v81_macos_vision_ocr_probe",
    "linear_axiom_v82_structure_confidence_audit",
    "linear_axiom_v83_general_concept_web_qa_audit",
    "linear_axiom_v84_broad_concept_bridge",
    "linear_axiom_v85b_free_generator_comparison_k3",
    "linear_axiom_v86_structured_generation_scaffold",
    "linear_axiom_v87_web_local_model_scaffold_audit",
    "linear_axiom_v88_web_free_model_comparison",
    "linear_axiom_v89_web_broad_local_model_audit",
    "linear_axiom_v90_web_answer_surface_precision",
    "linear_axiom_v91_web_surface_projection_regression",
    "linear_axiom_v92_web_broad_free_model_comparison",
    "linear_axiom_v93_gpt2_template_first_guard",
    "linear_axiom_v94_web_solution_value_surface",
    "linear_axiom_v95_web_cross_concept_synthesis",
    "linear_axiom_v96_new_document_onboarding_smoke",
    "linear_axiom_v97_adaptive_document_structure_router",
    "linear_axiom_v98_generic_document_web_qa",
    "linear_axiom_v99_fresh_external_pdf_generalization",
    "linear_axiom_v100_fresh_external_pdf_web_surface",
    "linear_axiom_v101_selective_ocr_expansion",
    "linear_axiom_v102_ocr_anchor_induction",
    "linear_axiom_v103_external_pdf_anchor_web_promotion",
    "linear_axiom_v104_external_claim_decomposition_guard",
]
REQUIRED_DOCS = [
    "PROJECT_PLAN_AND_CONTEXT_20260611.md",
    "PROJECT_PIVOT_AND_PLAN.md",
    "PROJECT_CONTINUATION_PLAN_20260611.md",
    "EXPERIMENT_LOG.md",
    "LINEAR_AXIOM_EXPERIMENT_JOURNAL_20260611.md",
    "axiom/PROJECT_STATUS.md",
    "axiom/docs/final_report_pack.md",
    "axiom/docs/FINAL_HUMAN_AUDIT_NOTES.md",
    "axiom/docs/linear_axiom_rag_sota_plan.md",
    "axiom/docs/auto_structure_development_plan.md",
    "axiom/docs/next_auto_structure_experiments.md",
    "axiom/docs/report_writing_brief_20260621.md",
    "outputs/linearaxiom_final_summary_slides.pptx",
    "outputs/linearaxiom_web_demo.mp4",
    "axiom/scripts/build_final_summary_slides.mjs",
    "axiom/scripts/record_web_demo.mjs",
    "axiom/scripts/web_ui_e2e_audit.mjs",
    "axiom/scripts/run_linear_experiment_v56.sh",
    "axiom/src/axiom/caption_table_structure_benchmark_experiment.py",
    "axiom/scripts/run_linear_experiment_v57.sh",
    "axiom/src/axiom/guarded_metadata_suppression_experiment.py",
    "axiom/scripts/run_linear_experiment_v58.sh",
    "axiom/src/axiom/production_guarded_web_default_experiment.py",
    "axiom/scripts/run_linear_experiment_v59.sh",
    "axiom/src/axiom/local_model_structure_induction_experiment.py",
    "axiom/scripts/run_linear_experiment_v60.sh",
    "axiom/src/axiom/context_window_structure_proposal_experiment.py",
    "axiom/scripts/run_linear_experiment_v61.sh",
    "axiom/src/axiom/distilled_parser_feature_structure_experiment.py",
    "axiom/scripts/run_linear_experiment_v62.sh",
    "axiom/src/axiom/exercise_anchor_repair_experiment.py",
    "axiom/scripts/run_linear_experiment_v63.sh",
    "axiom/src/axiom/exercise_anchor_guarded_root_experiment.py",
    "axiom/scripts/run_linear_experiment_v64.sh",
    "axiom/scripts/run_linear_experiment_v65.sh",
    "axiom/src/axiom/web_presentation_audit_experiment.py",
    "axiom/scripts/run_linear_experiment_v66.sh",
    "axiom/src/axiom/web_answer_focus_audit_experiment.py",
    "axiom/scripts/run_linear_experiment_v67.sh",
    "axiom/src/axiom/natural_web_query_audit_experiment.py",
    "axiom/scripts/run_linear_experiment_v68.sh",
    "axiom/data/eval_sets/linear_algebra_v68_natural_web_queries_v0.jsonl",
    "axiom/src/axiom/semantic_block_web_audit_experiment.py",
    "axiom/scripts/run_linear_experiment_v69.sh",
    "axiom/data/eval_sets/linear_algebra_v69_semantic_block_queries_v0.jsonl",
    "axiom/src/axiom/cross_parser_semantic_registry_experiment.py",
    "axiom/scripts/run_linear_experiment_v70.sh",
    "axiom/src/axiom/semantic_marker_ocr_robustness_experiment.py",
    "axiom/scripts/run_linear_experiment_v71.sh",
    "axiom/src/axiom/semantic_number_ocr_robustness_experiment.py",
    "axiom/scripts/run_linear_experiment_v72.sh",
    "axiom/src/axiom/semantic_number_ocr_precision_guard_experiment.py",
    "axiom/scripts/run_linear_experiment_v73.sh",
    "axiom/src/axiom/web_app.py",
    "axiom/src/axiom/web_semantic_ocr_query_normalization_experiment.py",
    "axiom/scripts/run_linear_experiment_v74.sh",
    "axiom/src/axiom/semantic_combined_ocr_robustness_experiment.py",
    "axiom/scripts/run_linear_experiment_v75.sh",
    "axiom/src/axiom/semantic_selective_ocr_guard_experiment.py",
    "axiom/scripts/run_linear_experiment_v76.sh",
    "axiom/src/axiom/semantic_anchor_context_guard_experiment.py",
    "axiom/scripts/run_linear_experiment_v77.sh",
    "axiom/src/axiom/web_semantic_anchor_guard_regression_experiment.py",
    "axiom/scripts/run_linear_experiment_v78.sh",
    "axiom/scripts/run_linear_experiment_v79.sh",
    "axiom/src/axiom/unified_ocr_structure_surface_experiment.py",
    "axiom/scripts/run_linear_experiment_v80.sh",
    "axiom/scripts/macos_vision_ocr.swift",
    "axiom/src/axiom/macos_vision_ocr_probe_experiment.py",
    "axiom/scripts/run_linear_experiment_v81.sh",
    "axiom/src/axiom/structure_confidence_audit_experiment.py",
    "axiom/scripts/run_linear_experiment_v82.sh",
    "axiom/data/eval_sets/linear_algebra_v83_general_concept_qa_v0.jsonl",
    "axiom/src/axiom/general_concept_web_qa_audit_experiment.py",
    "axiom/scripts/run_linear_experiment_v83.sh",
    "axiom/data/eval_sets/linear_algebra_v84_broad_concept_bridge_v0.jsonl",
    "axiom/src/axiom/broad_concept_bridge_experiment.py",
    "axiom/scripts/run_linear_experiment_v84.sh",
    "axiom/data/eval_sets/linear_algebra_v85_free_generator_comparison_v0.jsonl",
    "axiom/src/axiom/free_generator_comparison_experiment.py",
    "axiom/scripts/run_linear_experiment_v85.sh",
    "axiom/scripts/run_linear_experiment_v85b.sh",
    "axiom/docs/free_model_comparison_plan_20260621.md",
    "axiom/src/axiom/structured_generation_scaffold_experiment.py",
    "axiom/scripts/run_linear_experiment_v86.sh",
    "axiom/src/axiom/web_local_model_scaffold_audit_experiment.py",
    "axiom/scripts/run_linear_experiment_v87.sh",
    "axiom/src/axiom/web_free_model_comparison_experiment.py",
    "axiom/scripts/run_linear_experiment_v88.sh",
    "axiom/src/axiom/web_broad_local_model_audit_experiment.py",
    "axiom/scripts/run_linear_experiment_v89.sh",
    "axiom/src/axiom/web_answer_surface_precision_experiment.py",
    "axiom/scripts/run_linear_experiment_v90.sh",
    "axiom/src/axiom/web_surface_projection_regression_experiment.py",
    "axiom/scripts/run_linear_experiment_v91.sh",
    "axiom/src/axiom/web_broad_free_model_comparison_experiment.py",
    "axiom/scripts/run_linear_experiment_v92.sh",
    "axiom/src/axiom/web_template_first_guard_experiment.py",
    "axiom/scripts/run_linear_experiment_v93.sh",
    "axiom/src/axiom/web_solution_value_surface_experiment.py",
    "axiom/scripts/run_linear_experiment_v94.sh",
    "axiom/src/axiom/web_cross_concept_synthesis_experiment.py",
    "axiom/scripts/run_linear_experiment_v95.sh",
    "axiom/src/axiom/new_document_onboarding_smoke_experiment.py",
    "axiom/scripts/run_linear_experiment_v96.sh",
    "axiom/src/axiom/adaptive_document_structure_router_experiment.py",
    "axiom/scripts/run_linear_experiment_v97.sh",
    "axiom/src/axiom/generic_document_web_app.py",
    "axiom/src/axiom/generic_document_web_qa_experiment.py",
    "axiom/scripts/run_linear_experiment_v98.sh",
    "axiom/scripts/run_generic_document_web_app.sh",
    "axiom/data/processed_adaptive_document_router_v0/adaptive_documents_v0/chunks.jsonl",
    "axiom/data/processed_adaptive_document_router_v0/adaptive_documents_v0/manifest.jsonl",
    "axiom/src/axiom/fresh_external_pdf_generalization_experiment.py",
    "axiom/scripts/run_linear_experiment_v99.sh",
    "axiom/data/processed_external_fresh_pdf_v99/fresh_external_pdf_v99/chunks.jsonl",
    "axiom/data/processed_external_fresh_pdf_v99/fresh_external_pdf_v99/manifest.jsonl",
    "axiom/src/axiom/fresh_external_pdf_web_app.py",
    "axiom/src/axiom/fresh_external_pdf_web_surface_experiment.py",
    "axiom/scripts/run_fresh_external_pdf_web_app.sh",
    "axiom/scripts/run_linear_experiment_v100.sh",
    "axiom/src/axiom/selective_ocr_expansion_experiment.py",
    "axiom/scripts/run_linear_experiment_v101.sh",
    "axiom/src/axiom/ocr_anchor_induction_experiment.py",
    "axiom/scripts/run_linear_experiment_v102.sh",
    "axiom/src/axiom/fresh_external_pdf_anchor_web_promotion_experiment.py",
    "axiom/scripts/run_linear_experiment_v103.sh",
    "axiom/src/axiom/external_claim_decomposition_guard_experiment.py",
    "axiom/scripts/run_linear_experiment_v104.sh",
    "axiom/data/processed_external_fresh_pdf_v103/fresh_external_pdf_v103_anchor_ocr/chunks.jsonl",
    "axiom/data/processed_external_fresh_pdf_v103/fresh_external_pdf_v103_anchor_ocr/manifest.jsonl",
]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_artifact_status(runs_root: Path, run_name: str) -> dict[str, Any]:
    run_dir = runs_root / run_name
    expected = ["results.json", "summary.md", "rows.jsonl"]
    existing = [name for name in expected if (run_dir / name).exists()]
    return {
        "kind": "run",
        "name": run_name,
        "path": str(run_dir),
        "exists": run_dir.exists(),
        "existing_files": existing,
        "missing_files": [name for name in expected if name not in existing],
        "ok": run_dir.exists() and "results.json" in existing and "summary.md" in existing,
    }


def doc_status(root: Path, doc_name: str) -> dict[str, Any]:
    path = root / doc_name
    return {
        "kind": "doc",
        "name": doc_name,
        "path": str(path),
        "exists": path.exists(),
        "size": path.stat().st_size if path.exists() else 0,
        "ok": path.exists() and path.stat().st_size > 0 if path.exists() else False,
    }


def extract_key_metrics(root: Path) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    v21_path = root / "axiom/runs/linear_axiom_v21_unseen_holdout_generation/results.json"
    if v21_path.exists():
        v21 = load_json(v21_path)
        metrics["v21_generation"] = {
            row["condition"]: {
                "targeted_supported_rate": row["targeted_supported_rate"],
                "strict_citation_error_rate": row["strict_citation_error_rate"],
                "unsupported_false_after_targeted_retry_rate": row["unsupported_false_after_targeted_retry_rate"],
                "unsupported_refusal_rate": row["unsupported_refusal_rate"],
            }
            for row in v21.get("summaries", [])
        }
    v22_path = root / "axiom/runs/linear_axiom_v22_4_adaptive_graph_policy_selection/results.json"
    if v22_path.exists():
        v22 = load_json(v22_path)
        metrics["v22_policy"] = v22.get("policy", {})
    v23_path = root / "axiom/runs/linear_axiom_v23_human_audit_snapshot/results.json"
    if v23_path.exists():
        v23 = load_json(v23_path)
        metrics["v23_audit"] = v23.get("summary", {})
    v25_path = root / "axiom/runs/linear_axiom_v25_oracle_blind_metadata_ablation/results.json"
    if v25_path.exists():
        v25 = load_json(v25_path)
        metrics["v25_metadata_ablation"] = {row["mode"]: row for row in v25.get("summaries", [])}
    v26_path = root / "axiom/runs/linear_axiom_v26_selective_query_metadata_recovery/results.json"
    if v26_path.exists():
        v26 = load_json(v26_path)
        metrics["v26_query_recovery"] = {row["mode"]: row for row in v26.get("summaries", [])}
    v27_path = root / "axiom/runs/linear_axiom_v27_selective_query_generation_recovery/results.json"
    if v27_path.exists():
        v27 = load_json(v27_path)
        metrics["v27_query_generation_recovery"] = {row["mode"]: row for row in v27.get("summaries", [])}
    v28_path = root / "axiom/runs/linear_axiom_v28_expanded_query_generation_recovery/results.json"
    if v28_path.exists():
        v28 = load_json(v28_path)
        metrics["v28_expanded_query_generation"] = {row["mode"]: row for row in v28.get("summaries", [])}
    v29_path = root / "axiom/runs/linear_axiom_v29_refined_query_generation_recovery/results.json"
    if v29_path.exists():
        v29 = load_json(v29_path)
        metrics["v29_refined_query_generation"] = {row["mode"]: row for row in v29.get("summaries", [])}
    for run_name, metric_name in (
        ("linear_axiom_v30_frozen_refined_query_fresh_holdout", "v30_fresh_refined_generation"),
        ("linear_axiom_v31_fresh_holdout_parser_ablation", "v31_fresh_parser_ablation"),
        ("linear_axiom_v32_registry_query_fresh_holdout_recovery", "v32_registry_recovery"),
        ("linear_axiom_v33_disambiguated_registry_fresh_holdout", "v33_disambiguated_registry"),
        ("linear_axiom_v34_unicode_formula_normalized_registry", "v34_unicode_formula_registry"),
        ("linear_axiom_v37_multilingual_registry_query_local_0_5b", "v37_multilingual_0_5b"),
        ("linear_axiom_v37_multilingual_registry_query_local_1_5b", "v37_multilingual_1_5b"),
        (
            "linear_axiom_v38_model_comparison_local/Qwen__Qwen2.5-0.5B-Instruct",
            "v38_qwen_0_5b_model_comparison",
        ),
        (
            "linear_axiom_v38_model_comparison_local/Qwen__Qwen2.5-1.5B-Instruct",
            "v38_qwen_1_5b_model_comparison",
        ),
        ("linear_axiom_v39_operational_timed_registry_local_0_5b", "v39_operational_timing_0_5b"),
    ):
        path = root / "axiom/runs" / run_name / "results.json"
        if path.exists():
            run = load_json(path)
            metrics[metric_name] = {
                f"{row['mode']}::{row.get('context', '')}": row for row in run.get("summaries", [])
            }
    v35_path = root / "axiom/runs/linear_axiom_v35_document_parse_style_benchmark/results.json"
    if v35_path.exists():
        v35 = load_json(v35_path)
        metrics["v35_document_parse_structure"] = {
            row["strategy"]: {
                "full_support_rate": row["full_support_rate"],
                "role_match_rate": row["role_match_rate"],
                "section_match_rate": row["section_match_rate"],
                "exercise_match_rate": row["exercise_match_rate"],
                "formula_normalization_hits": row["formula_normalization_hits"],
            }
            for row in v35.get("summaries", [])
        }
    v36_path = root / "axiom/runs/linear_axiom_v36_auto_registry_benchmark/results.json"
    if v36_path.exists():
        v36 = load_json(v36_path)
        metrics["v36_auto_registry"] = {
            row["mode"]: {
                "runtime_concept_coverage": row["runtime_concept_coverage"],
                "evidence_package_supported_rate": row["evidence_package_supported_rate"],
                "unsupported_empty_selection_rate": row["unsupported_empty_selection_rate"],
            }
            for row in v36.get("summaries", [])
        }
    v42_path = root / "axiom/runs/linear_axiom_v42_parser_ocr_structure_benchmark/results.json"
    if v42_path.exists():
        v42 = load_json(v42_path)
        metrics["v42_parser_ocr_structure"] = {
            row["variant"]: {
                "section_anchor_rate": row["section_anchor_rate"],
                "exercise_anchor_rate": row["exercise_anchor_rate"],
                "full_support_rate": row["full_support_rate"],
                "concept_match_rate": row["concept_match_rate"],
                "keyword_match_rate": row["keyword_match_rate"],
            }
            for row in v42.get("summaries", [])
        }
    v43_path = root / "axiom/runs/linear_axiom_v43_parser_assisted_registry/results.json"
    if v43_path.exists():
        v43 = load_json(v43_path)
        metrics["v43_parser_assisted_registry"] = {
            row["mode"]: {
                "runtime_concept_coverage": row["runtime_concept_coverage"],
                "evidence_package_supported_rate": row["evidence_package_supported_rate"],
                "unsupported_empty_selection_rate": row["unsupported_empty_selection_rate"],
            }
            for row in v43.get("summaries", [])
        }
    for run_name, metric_name in (
        ("linear_axiom_v44_real_parser_adapter_benchmark", "v44_real_parser_adapters"),
        ("linear_axiom_v45_parser_robust_solution_heading_recovery", "v45_parser_robust_headings"),
    ):
        path = root / "axiom/runs" / run_name / "results.json"
        if path.exists():
            run = load_json(path)
            metrics[metric_name] = {
                row["adapter"]: {
                    "solution_heading_mode": run.get("solution_heading_mode"),
                    "section_anchor_rate": row["section_anchor_rate"],
                    "exercise_anchor_rate": row["exercise_anchor_rate"],
                    "solution_exercise_count": row["solution_exercise_count"],
                    "full_support_rate": row["full_support_rate"],
                    "concept_match_rate": row["concept_match_rate"],
                    "keyword_match_rate": row["keyword_match_rate"],
                    "extract_sec": row["extract_sec"],
                }
                for row in run.get("summaries", [])
            }
    v46_path = root / "axiom/runs/linear_axiom_v46_real_parser_registry_stress/results.json"
    if v46_path.exists():
        v46 = load_json(v46_path)
        keep_modes = {
            "naive_auto_registry",
            "parser_phrase_registry",
            "seeded_parser_induced",
            "seeded_parser_validated",
            "localized_registry_query",
        }
        keep_conditions = {
            ("pymupdf", "strict"),
            ("pypdf", "strict"),
            ("pypdf", "inline"),
            ("poppler_layout", "strict"),
            ("poppler_layout", "inline"),
        }
        metrics["v46_real_parser_registry_stress"] = {
            f"{row['adapter']}::{row['heading_mode']}::{row['mode']}": {
                "solution_exercise_count": row["solution_exercise_count"],
                "runtime_concept_coverage": row["runtime_concept_coverage"],
                "evidence_package_supported_rate": row["evidence_package_supported_rate"],
                "english_support": row["datasets"].get("english_fresh", {}).get(
                    "evidence_package_supported_rate"
                ),
                "korean_mixed_support": row["datasets"].get("korean_mixed", {}).get(
                    "evidence_package_supported_rate"
                ),
                "unsupported_empty_selection_rate": row["unsupported_empty_selection_rate"],
            }
            for row in v46.get("summaries", [])
            if row["mode"] in keep_modes and (row["adapter"], row["heading_mode"]) in keep_conditions
        }
    v47_path = root / "axiom/runs/linear_axiom_v47_localized_alias_induction/results.json"
    if v47_path.exists():
        v47 = load_json(v47_path)
        metrics["v47_localized_alias_induction"] = {
            row["mode"]: {
                "runtime_concept_coverage": row["runtime_concept_coverage"],
                "evidence_package_supported_rate": row["evidence_package_supported_rate"],
                "unsupported_empty_selection_rate": row["unsupported_empty_selection_rate"],
                "avg_mapper_latency_sec": row["avg_mapper_latency_sec"],
                "model_load_sec": row["model_load_sec"],
                "failed_answerable_ids": row["failed_answerable_ids"],
            }
            for row in v47.get("summaries", [])
        }
    v48_path = root / "axiom/runs/linear_axiom_v48_fresh_localized_alias_holdout/results.json"
    if v48_path.exists():
        v48 = load_json(v48_path)
        metrics["v48_fresh_localized_alias_holdout"] = {
            row["mode"]: {
                "runtime_concept_coverage": row["runtime_concept_coverage"],
                "evidence_package_supported_rate": row["evidence_package_supported_rate"],
                "unsupported_empty_selection_rate": row["unsupported_empty_selection_rate"],
                "avg_mapper_latency_sec": row["avg_mapper_latency_sec"],
                "model_load_sec": row["model_load_sec"],
                "failed_answerable_ids": row["failed_answerable_ids"],
            }
            for row in v48.get("summaries", [])
        }
    v49_path = root / "axiom/runs/linear_axiom_v49_web_qa_evaluation/results.json"
    if v49_path.exists():
        v49 = load_json(v49_path)
        metrics["v49_web_qa_evaluation"] = {
            f"{row['condition']}::{row['mode']}": {
                "answerable_evidence_support_rate": row["answerable_evidence_support_rate"],
                "unsupported_empty_selection_rate": row["unsupported_empty_selection_rate"],
                "unsupported_false_evidence_rate": row["unsupported_false_evidence_rate"],
                "avg_latency_sec": row["avg_latency_sec"],
                "failed_answerable_ids": row["failed_answerable_ids"],
                "unsupported_with_evidence_ids": row["unsupported_with_evidence_ids"],
            }
            for row in v49.get("summaries", [])
        }
    v51_path = root / "axiom/runs/linear_axiom_v51_automatic_layout_structure_benchmark/results.json"
    if v51_path.exists():
        v51 = load_json(v51_path)
        metrics["v51_automatic_layout_structure"] = {
            f"{row['adapter']}::{row['mode']}": {
                "section_f1": row["section_f1"],
                "exercise_f1": row["exercise_f1"],
                "eval_section_recall": row["eval_section_recall"],
                "eval_exercise_recall": row["eval_exercise_recall"],
                "formula_target_recall": row["formula_target_recall"],
                "false_section_count": row["false_section_count"],
                "missed_section_count": row["missed_section_count"],
                "false_exercise_count": row["false_exercise_count"],
                "missed_exercise_count": row["missed_exercise_count"],
            }
            for row in v51.get("summaries", [])
        }
    v52_path = root / "axiom/runs/linear_axiom_v52_formula_ocr_normalization/results.json"
    if v52_path.exists():
        v52 = load_json(v52_path)
        metrics["v52_formula_ocr_normalization"] = {
            f"{row['adapter']}::{row['mode']}": {
                "global_target_recall": row["global_target_recall"],
                "section_target_recall": row["section_target_recall"],
                "row_all_formula_rate": row["row_all_formula_rate"],
                "missed_global_targets": row["missed_global_targets"],
                "section_missed_targets": row["section_missed_targets"],
                "extract_sec": row["extract_sec"],
            }
            for row in v52.get("summaries", [])
        }
    v53_path = root / "axiom/runs/linear_axiom_v53_formula_evidence_path/results.json"
    if v53_path.exists():
        v53 = load_json(v53_path)
        metrics["v53_formula_evidence_path"] = {
            row["condition"]: {
                "answerable_evidence_support_rate": row["answerable_evidence_support_rate"],
                "answerable_top1_support_rate": row["answerable_top1_support_rate"],
                "answerable_formula_all_target_rate": row["answerable_formula_all_target_rate"],
                "answerable_top1_formula_all_target_rate": row[
                    "answerable_top1_formula_all_target_rate"
                ],
                "unsupported_empty_selection_rate": row["unsupported_empty_selection_rate"],
                "unsupported_false_evidence_rate": row["unsupported_false_evidence_rate"],
                "failed_answerable_ids": row["failed_answerable_ids"],
                "failed_top1_ids": row["failed_top1_ids"],
                "unsupported_with_evidence_ids": row["unsupported_with_evidence_ids"],
            }
            for row in v53.get("summaries", [])
        }
    v54_path = root / "axiom/runs/linear_axiom_v54_broad_web_top1_audit/results.json"
    if v54_path.exists():
        v54 = load_json(v54_path)
        metrics["v54_broad_web_top1_audit"] = {
            f"{row['condition']}::{row['eval_dataset']}": {
                "answerable_evidence_support_rate": row["answerable_evidence_support_rate"],
                "answerable_top1_support_rate": row["answerable_top1_support_rate"],
                "top1_section_match_rate": row["top1_section_match_rate"],
                "top1_exercise_match_rate": row["top1_exercise_match_rate"],
                "unsupported_empty_selection_rate": row["unsupported_empty_selection_rate"],
                "unsupported_false_evidence_rate": row["unsupported_false_evidence_rate"],
                "failed_top1_ids": row["failed_top1_ids"],
                "unsupported_with_evidence_ids": row["unsupported_with_evidence_ids"],
            }
            for row in v54.get("summaries", [])
        }
    v55_path = root / "axiom/runs/linear_axiom_v55_web_user_audit/results.json"
    if v55_path.exists():
        v55 = load_json(v55_path)
        summary = v55.get("summary", {})
        metrics["v55_web_user_audit"] = {
            "demo_ready_rate": summary.get("demo_ready_rate"),
            "answerable_demo_ready_rate": summary.get("answerable_demo_ready_rate"),
            "unsupported_demo_ready_rate": summary.get("unsupported_demo_ready_rate"),
            "answerable_evidence_support_rate": summary.get("answerable_evidence_support_rate"),
            "answerable_top1_support_rate": summary.get("answerable_top1_support_rate"),
            "unsupported_empty_selection_rate": summary.get("unsupported_empty_selection_rate"),
            "citation_clean_rate": summary.get("citation_clean_rate"),
            "cold_start_latency_sec": summary.get("cold_start_latency_sec"),
            "warm_avg_latency_sec": summary.get("warm_avg_latency_sec"),
            "failed_demo_ids": summary.get("failed_demo_ids"),
            "readiness_reason_counts": summary.get("readiness_reason_counts"),
        }
    v56_path = root / "axiom/runs/linear_axiom_v56_web_ui_e2e_audit/results.json"
    if v56_path.exists():
        v56 = load_json(v56_path)
        summary = v56.get("summary", {})
        metrics["v56_web_ui_e2e_audit"] = {
            "ui_ok_rate": summary.get("ui_ok_rate"),
            "failed_ids": summary.get("failed_ids"),
            "avg_latency_sec": summary.get("avg_latency_sec"),
            "max_latency_sec": summary.get("max_latency_sec"),
            "server_started_by_experiment": summary.get("server_started_by_experiment"),
        }
    v57_path = root / "axiom/runs/linear_axiom_v57_caption_table_structure_benchmark/results.json"
    if v57_path.exists():
        v57 = load_json(v57_path)
        metrics["v57_caption_table_structure_benchmark"] = {
            row["strategy"]: {
                "figure_or_table_content_rate": row["figure_or_table_content_rate"],
                "metadata_suspicious_rate": row["metadata_suspicious_rate"],
                "metadata_suspicious_count": row["metadata_suspicious_count"],
                "caption_content_safe_metadata_rate": row["caption_content_safe_metadata_rate"],
                "duplicate_chunk_id_rate": row["duplicate_chunk_id_rate"],
                "reason_counts": row["reason_counts"],
            }
            for row in v57.get("summaries", [])
        }
    v58_path = root / "axiom/runs/linear_axiom_v58_guarded_metadata_suppression/results.json"
    if v58_path.exists():
        v58 = load_json(v58_path)
        metrics["v58_guarded_metadata_suppression"] = {
            "transform_summary": v58.get("transform_summary", {}),
            "web_summaries": {
                f"{row['suite']}::{row['root_label']}": {
                    "answerable_evidence_support_rate": row["answerable_evidence_support_rate"],
                    "answerable_top1_support_rate": row["answerable_top1_support_rate"],
                    "demo_ready_rate": row["demo_ready_rate"],
                    "unsupported_empty_selection_rate": row["unsupported_empty_selection_rate"],
                    "unsupported_expected_refusal_rate": row["unsupported_expected_refusal_rate"],
                    "unsupported_with_evidence_ids": row["unsupported_with_evidence_ids"],
                    "failed_top1_ids": row["failed_top1_ids"],
                }
                for row in v58.get("web_summaries", [])
            },
        }
    v59_path = root / "axiom/runs/linear_axiom_v59_production_guarded_web_default/results.json"
    if v59_path.exists():
        v59 = load_json(v59_path)
        metrics["v59_production_guarded_web_default"] = {
            "production_contract": v59.get("production_contract", {}),
            "pass_summary": v59.get("pass_summary", {}),
            "web_summaries": {
                f"{row['suite']}::{row['root_label']}": {
                    "answerable_evidence_support_rate": row["answerable_evidence_support_rate"],
                    "answerable_top1_support_rate": row["answerable_top1_support_rate"],
                    "demo_ready_rate": row["demo_ready_rate"],
                    "unsupported_empty_selection_rate": row["unsupported_empty_selection_rate"],
                    "unsupported_expected_refusal_rate": row["unsupported_expected_refusal_rate"],
                    "unsupported_with_evidence_ids": row["unsupported_with_evidence_ids"],
                    "failed_top1_ids": row["failed_top1_ids"],
                }
                for row in v59.get("web_summaries", [])
            },
        }
    v60_path = root / "axiom/runs/linear_axiom_v60_local_model_structure_induction/results.json"
    if v60_path.exists():
        v60 = load_json(v60_path)
        metrics["v60_local_model_structure_induction"] = {
            "sample_summary": v60.get("sample_summary", {}),
            "summaries": {
                row["model_id"]: {
                    "model_accuracy": row["model_accuracy"],
                    "guarded_accuracy": row["guarded_accuracy"],
                    "model_macro_f1": row["model_macro_f1"],
                    "guarded_macro_f1": row["guarded_macro_f1"],
                    "model_structural_recall": row["model_structural_recall"],
                    "guarded_structural_recall": row["guarded_structural_recall"],
                    "model_false_structural_on_irrelevant_rate": row[
                        "model_false_structural_on_irrelevant_rate"
                    ],
                    "guarded_false_structural_on_irrelevant_rate": row[
                        "guarded_false_structural_on_irrelevant_rate"
                    ],
                    "guard_rejection_rate": row["guard_rejection_rate"],
                    "avg_latency_sec": row["avg_latency_sec"],
                    "failed_structural_ids": row["failed_structural_ids"],
                }
                for row in v60.get("summaries", [])
            },
        }
    v61_path = root / "axiom/runs/linear_axiom_v61_context_window_structure_proposal/results.json"
    if v61_path.exists():
        v61 = load_json(v61_path)
        metrics["v61_context_window_structure_proposal"] = {
            "sample_summary": v61.get("sample_summary", {}),
            "summaries": {
                f"{row['model_id']}::{row['prompt_mode']}": {
                    "model_accuracy": row["model_accuracy"],
                    "guarded_accuracy": row["guarded_accuracy"],
                    "model_macro_f1": row["model_macro_f1"],
                    "guarded_macro_f1": row["guarded_macro_f1"],
                    "guarded_structural_recall": row["guarded_structural_recall"],
                    "model_false_structural_on_irrelevant_rate": row[
                        "model_false_structural_on_irrelevant_rate"
                    ],
                    "guarded_false_structural_on_irrelevant_rate": row[
                        "guarded_false_structural_on_irrelevant_rate"
                    ],
                    "guard_rejection_rate": row["guard_rejection_rate"],
                    "avg_latency_sec": row["avg_latency_sec"],
                    "failed_structural_ids": row["failed_structural_ids"],
                }
                for row in v61.get("summaries", [])
            },
            "comparisons": {
                row["model_id"]: {
                    "guarded_accuracy_delta": row["guarded_accuracy_delta"],
                    "guarded_macro_f1_delta": row["guarded_macro_f1_delta"],
                    "guarded_structural_recall_delta": row["guarded_structural_recall_delta"],
                    "model_false_structural_delta": row["model_false_structural_delta"],
                    "recovered_structural_ids": row["recovered_structural_ids"],
                    "new_failed_structural_ids": row["new_failed_structural_ids"],
                }
                for row in v61.get("comparisons", [])
            },
        }
    v62_path = root / "axiom/runs/linear_axiom_v62_distilled_parser_features/results.json"
    if v62_path.exists():
        v62 = load_json(v62_path)
        metrics["v62_distilled_parser_features"] = {
            "sample_summary": v62.get("sample_summary", {}),
            "summaries": {
                f"{row['model_id']}::{row['prompt_mode']}": {
                    "model_accuracy": row["model_accuracy"],
                    "guarded_accuracy": row["guarded_accuracy"],
                    "model_macro_f1": row["model_macro_f1"],
                    "guarded_macro_f1": row["guarded_macro_f1"],
                    "guarded_structural_recall": row["guarded_structural_recall"],
                    "model_false_structural_on_irrelevant_rate": row[
                        "model_false_structural_on_irrelevant_rate"
                    ],
                    "guarded_false_structural_on_irrelevant_rate": row[
                        "guarded_false_structural_on_irrelevant_rate"
                    ],
                    "guard_rejection_rate": row["guard_rejection_rate"],
                    "avg_latency_sec": row["avg_latency_sec"],
                    "failed_structural_ids": row["failed_structural_ids"],
                }
                for row in v62.get("summaries", [])
            },
            "comparisons": {
                f"{row['model_id']}::{row['candidate_prompt_mode']}": {
                    "guarded_accuracy_delta": row["guarded_accuracy_delta"],
                    "guarded_macro_f1_delta": row["guarded_macro_f1_delta"],
                    "guarded_structural_recall_delta": row["guarded_structural_recall_delta"],
                    "model_false_structural_delta": row["model_false_structural_delta"],
                    "recovered_structural_ids": row["recovered_structural_ids"],
                    "new_failed_structural_ids": row["new_failed_structural_ids"],
                }
                for row in v62.get("comparisons", [])
            },
        }
    v63_path = root / "axiom/runs/linear_axiom_v63_exercise_anchor_repair/results.json"
    if v63_path.exists():
        v63 = load_json(v63_path)
        metrics["v63_exercise_anchor_repair"] = {
            "changed_label_rows": v63.get("changed_label_rows", []),
            "summaries": {
                f"{row['model_id']}::{row['policy']}::{row['eval_label_field']}": {
                    "accuracy": row["accuracy"],
                    "macro_f1": row["macro_f1"],
                    "structural_recall": row["structural_recall"],
                    "false_structural_on_irrelevant_rate": row[
                        "false_structural_on_irrelevant_rate"
                    ],
                    "exercise_precision": row["exercise_precision"],
                    "exercise_recall": row["exercise_recall"],
                    "failed_ids": row["failed_ids"],
                }
                for row in v63.get("summaries", [])
            },
            "anchor_metrics": {
                row["adapter"]: {
                    "gold_exercise_anchor_count": row["gold_exercise_anchor_count"],
                    "naive_anchor_count": row["naive_anchor_count"],
                    "header_suppression_anchor_count": row["header_suppression_anchor_count"],
                    "strict_repaired_anchor_count": row["strict_repaired_anchor_count"],
                    "rejected_header_candidate_count": row["rejected_header_candidate_count"],
                    "naive_precision": row["naive_precision"],
                    "naive_recall": row["naive_recall"],
                    "naive_f1": row["naive_f1"],
                    "header_suppression_precision": row["header_suppression_precision"],
                    "header_suppression_recall": row["header_suppression_recall"],
                    "header_suppression_f1": row["header_suppression_f1"],
                    "strict_precision": row["strict_precision"],
                    "strict_recall": row["strict_recall"],
                    "strict_f1": row["strict_f1"],
                }
                for row in v63.get("anchor_metrics", [])
            },
        }
    v64_path = root / "axiom/runs/linear_axiom_v64_exercise_anchor_guarded_root/results.json"
    if v64_path.exists():
        v64 = load_json(v64_path)
        metrics["v64_exercise_anchor_guarded_root"] = {
            "target_guarded_root": v64.get("target_guarded_root"),
            "transform_summary": v64.get("transform_summary", {}),
            "pass_summary": v64.get("pass_summary", {}),
            "web_summaries": {
                f"{row['suite']}::{row['root_label']}": {
                    "answerable_evidence_support_rate": row["answerable_evidence_support_rate"],
                    "answerable_top1_support_rate": row["answerable_top1_support_rate"],
                    "demo_ready_rate": row["demo_ready_rate"],
                    "unsupported_empty_selection_rate": row["unsupported_empty_selection_rate"],
                    "unsupported_expected_refusal_rate": row["unsupported_expected_refusal_rate"],
                    "failed_top1_ids": row["failed_top1_ids"],
                    "unsupported_with_evidence_ids": row["unsupported_with_evidence_ids"],
                }
                for row in v64.get("web_summaries", [])
            },
            "exercise_header_case_summaries": {
                row["root_label"]: {
                    "demo_ready_rate": row["demo_ready_rate"],
                    "top1_support_rate": row["top1_support_rate"],
                    "selected_suppressed_chunk_count": row["selected_suppressed_chunk_count"],
                    "rows_with_suppressed_selection": row["rows_with_suppressed_selection"],
                    "failed_demo_ids": row["failed_demo_ids"],
                }
                for row in v64.get("exercise_header_case_summaries", [])
            },
        }
    v65_path = root / "axiom/runs/linear_axiom_v65_production_exercise_anchor_default/results.json"
    if v65_path.exists():
        v65 = load_json(v65_path)
        metrics["v65_production_exercise_anchor_default"] = {
            "production_contract": v65.get("production_contract", {}),
            "pass_summary": v65.get("pass_summary", {}),
            "web_summaries": {
                f"{row['suite']}::{row['root_label']}": {
                    "answerable_evidence_support_rate": row["answerable_evidence_support_rate"],
                    "answerable_top1_support_rate": row["answerable_top1_support_rate"],
                    "demo_ready_rate": row["demo_ready_rate"],
                    "unsupported_empty_selection_rate": row["unsupported_empty_selection_rate"],
                    "unsupported_expected_refusal_rate": row["unsupported_expected_refusal_rate"],
                    "failed_top1_ids": row["failed_top1_ids"],
                    "unsupported_with_evidence_ids": row["unsupported_with_evidence_ids"],
                }
                for row in v65.get("web_summaries", [])
            },
        }
    v66_path = root / "axiom/runs/linear_axiom_v66_web_presentation_audit/results.json"
    if v66_path.exists():
        v66 = load_json(v66_path)
        summary = v66.get("summary", {})
        metrics["v66_web_presentation_audit"] = {
            "raw_presentation_ready_rate": summary.get("raw_presentation_ready_rate"),
            "sanitized_presentation_ready_rate": summary.get("sanitized_presentation_ready_rate"),
            "raw_display_noise_free_rate": summary.get("raw_display_noise_free_rate"),
            "sanitized_display_noise_free_rate": summary.get("sanitized_display_noise_free_rate"),
            "answerable_evidence_support_rate": summary.get("answerable_evidence_support_rate"),
            "answerable_top1_support_rate": summary.get("answerable_top1_support_rate"),
            "unsupported_empty_selection_rate": summary.get("unsupported_empty_selection_rate"),
            "display_noise_repaired_ids": summary.get("display_noise_repaired_ids"),
            "pass_summary": v66.get("pass_summary", {}),
        }
    v67_path = root / "axiom/runs/linear_axiom_v67_web_answer_focus_audit/results.json"
    if v67_path.exists():
        v67 = load_json(v67_path)
        summary = v67.get("summary", {})
        metrics["v67_web_answer_focus_audit"] = {
            "legacy_direct_first_line_rate": summary.get("legacy_direct_first_line_rate"),
            "focused_direct_first_line_rate": summary.get("focused_direct_first_line_rate"),
            "legacy_snippet_marker_rate": summary.get("legacy_snippet_marker_rate"),
            "focused_snippet_marker_rate": summary.get("focused_snippet_marker_rate"),
            "avg_legacy_first_line_len": summary.get("avg_legacy_first_line_len"),
            "avg_focused_first_line_len": summary.get("avg_focused_first_line_len"),
            "demo_ready_rate": summary.get("demo_ready_rate"),
            "answerable_evidence_support_rate": summary.get("answerable_evidence_support_rate"),
            "answerable_top1_support_rate": summary.get("answerable_top1_support_rate"),
            "unsupported_empty_selection_rate": summary.get("unsupported_empty_selection_rate"),
            "pass_summary": v67.get("pass_summary", {}),
        }
    v68_path = root / "axiom/runs/linear_axiom_v68_natural_web_query_audit/results.json"
    if v68_path.exists():
        v68 = load_json(v68_path)
        summary = v68.get("summary", {})
        metrics["v68_natural_web_query_audit"] = {
            "demo_ready_rate": summary.get("demo_ready_rate"),
            "answerable_demo_ready_rate": summary.get("answerable_demo_ready_rate"),
            "unsupported_demo_ready_rate": summary.get("unsupported_demo_ready_rate"),
            "answerable_evidence_support_rate": summary.get("answerable_evidence_support_rate"),
            "answerable_top1_support_rate": summary.get("answerable_top1_support_rate"),
            "answerable_answer_term_rate": summary.get("answerable_answer_term_rate"),
            "unsupported_empty_selection_rate": summary.get("unsupported_empty_selection_rate"),
            "citation_clean_rate": summary.get("citation_clean_rate"),
            "avg_latency_sec": summary.get("avg_latency_sec"),
            "max_latency_sec": summary.get("max_latency_sec"),
            "failed_demo_ids": summary.get("failed_demo_ids"),
            "pass_summary": v68.get("pass_summary", {}),
            "category_summaries": v68.get("category_summaries", {}),
        }
    v69_path = root / "axiom/runs/linear_axiom_v69_semantic_block_web_audit/results.json"
    if v69_path.exists():
        v69 = load_json(v69_path)
        metrics["v69_semantic_block_web_audit"] = {
            "summary": v69.get("summary", {}),
            "pass_summary": v69.get("pass_summary", {}),
        }
    v70_path = root / "axiom/runs/linear_axiom_v70_cross_parser_semantic_registry/results.json"
    if v70_path.exists():
        v70 = load_json(v70_path)
        metrics["v70_cross_parser_semantic_registry"] = {
            "summaries": v70.get("summaries", {}),
            "substring_collision_audit": {
                "target_count": v70.get("substring_collision_audit", {}).get("target_count"),
                "total_substring_hits": v70.get("substring_collision_audit", {}).get(
                    "total_substring_hits"
                ),
                "total_boundary_hits": v70.get("substring_collision_audit", {}).get("total_boundary_hits"),
                "total_collision_hits": v70.get("substring_collision_audit", {}).get("total_collision_hits"),
            },
            "pass_summary": v70.get("pass_summary", {}),
        }
    v71_path = root / "axiom/runs/linear_axiom_v71_semantic_marker_ocr_robustness/results.json"
    if v71_path.exists():
        v71 = load_json(v71_path)
        metrics["v71_semantic_marker_ocr_robustness"] = {
            "marker_damage": v71.get("marker_damage", {}),
            "summaries": v71.get("summaries", {}),
            "pass_summary": v71.get("pass_summary", {}),
        }
    v72_path = root / "axiom/runs/linear_axiom_v72_semantic_number_ocr_robustness/results.json"
    if v72_path.exists():
        v72 = load_json(v72_path)
        metrics["v72_semantic_number_ocr_robustness"] = {
            "number_damage": v72.get("number_damage", {}),
            "summaries": v72.get("summaries", {}),
            "pass_summary": v72.get("pass_summary", {}),
        }
    v73_path = root / "axiom/runs/linear_axiom_v73_semantic_number_ocr_precision_guard/results.json"
    if v73_path.exists():
        v73 = load_json(v73_path)
        metrics["v73_semantic_number_ocr_precision_guard"] = {
            "summaries": v73.get("summaries", {}),
            "precision_audit": v73.get("precision_audit", {}),
            "pass_summary": v73.get("pass_summary", {}),
        }
    v74_path = root / "axiom/runs/linear_axiom_v74_web_semantic_ocr_query_normalization/results.json"
    if v74_path.exists():
        v74 = load_json(v74_path)
        metrics["v74_web_semantic_ocr_query_normalization"] = {
            "summary": v74.get("summary", {}),
            "pass_summary": v74.get("pass_summary", {}),
        }
    v75_path = root / "axiom/runs/linear_axiom_v75_semantic_combined_ocr_robustness/results.json"
    if v75_path.exists():
        v75 = load_json(v75_path)
        metrics["v75_semantic_combined_ocr_robustness"] = {
            "summaries": v75.get("summaries", {}),
            "precision_audit": v75.get("precision_audit", {}),
            "pass_summary": v75.get("pass_summary", {}),
        }
    v76_path = root / "axiom/runs/linear_axiom_v76_selective_semantic_ocr_guard/results.json"
    if v76_path.exists():
        v76 = load_json(v76_path)
        metrics["v76_selective_semantic_ocr_guard"] = {
            "summaries": v76.get("summaries", {}),
            "repair_audits": v76.get("repair_audits", {}),
            "pass_summary": v76.get("pass_summary", {}),
        }
    v77_path = root / "axiom/runs/linear_axiom_v77_semantic_anchor_context_guard/results.json"
    if v77_path.exists():
        v77 = load_json(v77_path)
        metrics["v77_semantic_anchor_context_guard"] = {
            "summaries": v77.get("summaries", {}),
            "pair_audits": v77.get("pair_audits", {}),
            "pass_summary": v77.get("pass_summary", {}),
        }
    v78_path = root / "axiom/runs/linear_axiom_v78_web_semantic_anchor_guard_regression/results.json"
    if v78_path.exists():
        v78 = load_json(v78_path)
        metrics["v78_web_semantic_anchor_guard_regression"] = {
            "anchor_trap_summary": v78.get("anchor_trap_summary", {}),
            "v69_summary": v78.get("v69_summary", {}),
            "v74_summary": v78.get("v74_summary", {}),
            "pass_summary": v78.get("pass_summary", {}),
        }
    v79_path = root / "axiom/runs/linear_axiom_v79_anchor_guard_broad_web_regression_v68/results.json"
    if v79_path.exists():
        v79 = load_json(v79_path)
        metrics["v79_anchor_guard_broad_web_regression"] = {
            "summary": v79.get("summary", {}),
            "pass_summary": v79.get("pass_summary", {}),
        }
    v80_path = root / "axiom/runs/linear_axiom_v80_unified_ocr_structure_surface_audit/results.json"
    if v80_path.exists():
        v80 = load_json(v80_path)
        metrics["v80_unified_ocr_structure_surface_audit"] = {
            "surface_rows": v80.get("surface_rows", []),
            "pass_summary": v80.get("pass_summary", {}),
        }
    v81_path = root / "axiom/runs/linear_axiom_v81_macos_vision_ocr_probe/results.json"
    if v81_path.exists():
        v81 = load_json(v81_path)
        metrics["v81_macos_vision_ocr_probe"] = {
            "summary": v81.get("summary", {}),
            "pass_summary": v81.get("pass_summary", {}),
        }
    v82_path = root / "axiom/runs/linear_axiom_v82_structure_confidence_audit/results.json"
    if v82_path.exists():
        v82 = load_json(v82_path)
        metrics["v82_structure_confidence_audit"] = {
            "strategy_summaries": v82.get("strategy_summaries", []),
            "semantic_registry_delta": v82.get("semantic_registry_delta", {}),
            "pass_summary": v82.get("pass_summary", {}),
        }
    v83_path = root / "axiom/runs/linear_axiom_v83_general_concept_web_qa_audit/results.json"
    if v83_path.exists():
        v83 = load_json(v83_path)
        metrics["v83_general_concept_web_qa_audit"] = {
            "summary": v83.get("summary", {}),
            "category_summaries": v83.get("category_summaries", {}),
            "pass_summary": v83.get("pass_summary", {}),
        }
    v84_path = root / "axiom/runs/linear_axiom_v84_broad_concept_bridge/results.json"
    if v84_path.exists():
        v84 = load_json(v84_path)
        metrics["v84_broad_concept_bridge"] = {
            "strategy_summaries": v84.get("strategy_summaries", {}),
            "paired_improvements": v84.get("paired_improvements", {}),
            "pass_summary": v84.get("pass_summary", {}),
        }
    v85_path = root / "axiom/runs/linear_axiom_v85_free_generator_comparison/results.json"
    if v85_path.exists():
        v85 = load_json(v85_path)
        metrics["v85_free_generator_comparison_k1_diagnostic"] = {
            "model_summaries": v85.get("model_summaries", {}),
            "pass_summary": v85.get("pass_summary", {}),
            "selected_k": v85.get("selected_k"),
        }
    v85b_path = root / "axiom/runs/linear_axiom_v85b_free_generator_comparison_k3/results.json"
    if v85b_path.exists():
        v85b = load_json(v85b_path)
        metrics["v85b_free_generator_comparison_k3"] = {
            "model_summaries": v85b.get("model_summaries", {}),
            "pass_summary": v85b.get("pass_summary", {}),
            "selected_k": v85b.get("selected_k"),
        }
    v86_path = root / "axiom/runs/linear_axiom_v86_structured_generation_scaffold/results.json"
    if v86_path.exists():
        v86 = load_json(v86_path)
        metrics["v86_structured_generation_scaffold"] = {
            "summaries": v86.get("summaries", {}),
            "pass_summary": v86.get("pass_summary", {}),
            "selected_k": v86.get("selected_k"),
        }
    v87_path = root / "axiom/runs/linear_axiom_v87_web_local_model_scaffold_audit/results.json"
    if v87_path.exists():
        v87 = load_json(v87_path)
        metrics["v87_web_local_model_scaffold_audit"] = {
            "summary": v87.get("summary", {}),
            "pass_summary": v87.get("pass_summary", {}),
            "model_id": v87.get("model_id"),
        }
    v88_path = root / "axiom/runs/linear_axiom_v88_web_free_model_comparison/results.json"
    if v88_path.exists():
        v88 = load_json(v88_path)
        metrics["v88_web_free_model_comparison"] = {
            "model_summaries": v88.get("model_summaries", {}),
            "pass_summary": v88.get("pass_summary", {}),
            "models": v88.get("models", []),
        }
    v89_path = root / "axiom/runs/linear_axiom_v89_web_broad_local_model_audit/results.json"
    if v89_path.exists():
        v89 = load_json(v89_path)
        metrics["v89_web_broad_local_model_audit"] = {
            "summary": v89.get("summary", {}),
            "dataset_summaries": v89.get("dataset_summaries", {}),
            "pass_summary": v89.get("pass_summary", {}),
            "model_id": v89.get("model_id"),
        }
    v90_path = root / "axiom/runs/linear_axiom_v90_web_answer_surface_precision/results.json"
    if v90_path.exists():
        v90 = load_json(v90_path)
        metrics["v90_web_answer_surface_precision"] = {
            "baseline_summary": v90.get("baseline_summary", {}),
            "repaired_summary": v90.get("repaired_summary", {}),
            "pass_summary": v90.get("pass_summary", {}),
            "model_id": v90.get("model_id"),
        }
    v91_path = root / "axiom/runs/linear_axiom_v91_web_surface_projection_regression/results.json"
    if v91_path.exists():
        v91 = load_json(v91_path)
        metrics["v91_web_surface_projection_regression"] = {
            "summary": v91.get("summary", {}),
            "pass_summary": v91.get("pass_summary", {}),
            "model_id": v91.get("model_id"),
        }
    v92_path = root / "axiom/runs/linear_axiom_v92_web_broad_free_model_comparison/results.json"
    if v92_path.exists():
        v92 = load_json(v92_path)
        metrics["v92_web_broad_free_model_comparison"] = {
            "model_summaries": v92.get("model_summaries", {}),
            "dependency_diagnostics": v92.get("dependency_diagnostics", {}),
            "pass_summary": v92.get("pass_summary", {}),
            "models": v92.get("models", []),
            "source_row_count": v92.get("source_row_count"),
            "evaluated_row_count": v92.get("evaluated_row_count"),
        }
    v93_path = root / "axiom/runs/linear_axiom_v93_gpt2_template_first_guard/results.json"
    if v93_path.exists():
        v93 = load_json(v93_path)
        metrics["v93_gpt2_template_first_guard"] = {
            "summary": v93.get("summary", {}),
            "pass_summary": v93.get("pass_summary", {}),
            "model_id": v93.get("model_id"),
            "source_row_count": v93.get("source_row_count"),
            "evaluated_row_count": v93.get("evaluated_row_count"),
        }
    v94_path = root / "axiom/runs/linear_axiom_v94_web_solution_value_surface/results.json"
    if v94_path.exists():
        v94 = load_json(v94_path)
        metrics["v94_web_solution_value_surface"] = {
            "summary": v94.get("summary", {}),
            "pass_summary": v94.get("pass_summary", {}),
            "models": v94.get("models", []),
            "cases": [row.get("id") for row in v94.get("cases", [])],
        }
    v95_path = root / "axiom/runs/linear_axiom_v95_web_cross_concept_synthesis/results.json"
    if v95_path.exists():
        v95 = load_json(v95_path)
        metrics["v95_web_cross_concept_synthesis"] = {
            "summary": v95.get("summary", {}),
            "pass_summary": v95.get("pass_summary", {}),
            "models": v95.get("models", []),
            "cases": [row.get("id") for row in v95.get("cases", [])],
        }
    v96_path = root / "axiom/runs/linear_axiom_v96_new_document_onboarding_smoke/results.json"
    if v96_path.exists():
        v96 = load_json(v96_path)
        metrics["v96_new_document_onboarding_smoke"] = {
            "documents": v96.get("documents", []),
            "retrieval_summaries": v96.get("retrieval_summaries", []),
            "pass_summary": v96.get("pass_summary", {}),
            "parameters": v96.get("parameters", {}),
        }
    v97_path = root / "axiom/runs/linear_axiom_v97_adaptive_document_structure_router/results.json"
    if v97_path.exists():
        v97 = load_json(v97_path)
        metrics["v97_adaptive_document_structure_router"] = {
            "documents": v97.get("documents", []),
            "retrieval_summaries": v97.get("retrieval_summaries", []),
            "pass_summary": v97.get("pass_summary", {}),
            "parameters": v97.get("parameters", {}),
        }
    v98_path = root / "axiom/runs/linear_axiom_v98_generic_document_web_qa/results.json"
    if v98_path.exists():
        v98 = load_json(v98_path)
        metrics["v98_generic_document_web_qa"] = {
            "summary": v98.get("summary", {}),
            "pass_summary": v98.get("pass_summary", {}),
            "manifest": v98.get("manifest", {}),
            "parameters": v98.get("parameters", {}),
        }
    v99_path = root / "axiom/runs/linear_axiom_v99_fresh_external_pdf_generalization/results.json"
    if v99_path.exists():
        v99 = load_json(v99_path)
        metrics["v99_fresh_external_pdf_generalization"] = {
            "text_probes": v99.get("text_probes", []),
            "documents": v99.get("documents", []),
            "retrieval_summary": v99.get("retrieval_summary", {}),
            "pass_summary": v99.get("pass_summary", {}),
            "parameters": v99.get("parameters", {}),
        }
    v100_path = root / "axiom/runs/linear_axiom_v100_fresh_external_pdf_web_surface/results.json"
    if v100_path.exists():
        v100 = load_json(v100_path)
        metrics["v100_fresh_external_pdf_web_surface"] = {
            "summary": v100.get("summary", {}),
            "pass_summary": v100.get("pass_summary", {}),
            "parameters": v100.get("parameters", {}),
        }
    v101_path = root / "axiom/runs/linear_axiom_v101_selective_ocr_expansion/results.json"
    if v101_path.exists():
        v101 = load_json(v101_path)
        metrics["v101_selective_ocr_expansion"] = {
            "summaries": v101.get("summaries", {}),
            "pass_summary": v101.get("pass_summary", {}),
            "parameters": v101.get("parameters", {}),
        }
    v102_path = root / "axiom/runs/linear_axiom_v102_ocr_anchor_induction/results.json"
    if v102_path.exists():
        v102 = load_json(v102_path)
        metrics["v102_ocr_anchor_induction"] = {
            "summaries": v102.get("summaries", {}),
            "pass_summary": v102.get("pass_summary", {}),
            "parameters": v102.get("parameters", {}),
        }
    v103_path = root / "axiom/runs/linear_axiom_v103_external_pdf_anchor_web_promotion/results.json"
    if v103_path.exists():
        v103 = load_json(v103_path)
        metrics["v103_external_pdf_anchor_web_promotion"] = {
            "summary": v103.get("summary", {}),
            "pass_summary": v103.get("pass_summary", {}),
            "parameters": v103.get("parameters", {}),
            "documents": v103.get("documents", []),
        }
    v104_path = root / "axiom/runs/linear_axiom_v104_external_claim_decomposition_guard/results.json"
    if v104_path.exists():
        v104 = load_json(v104_path)
        metrics["v104_external_claim_decomposition_guard"] = {
            "summary": v104.get("summary", {}),
            "pass_summary": v104.get("pass_summary", {}),
            "parameters": v104.get("parameters", {}),
        }
    return metrics


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        f"- Required runs checked: `{experiment['run_count']}`",
        f"- Run failures: `{experiment['failed_run_count']}`",
        f"- Required docs checked: `{experiment['doc_count']}`",
        f"- Doc failures: `{experiment['failed_doc_count']}`",
        "",
        "## Key Metrics",
        "",
        "```json",
        json.dumps(experiment["key_metrics"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## Run Artifact Check",
        "",
        "| Run | OK | Missing |",
        "| --- | ---: | --- |",
    ]
    for row in experiment["run_status"]:
        lines.append(f"| `{row['name']}` | {row['ok']} | {', '.join(row['missing_files']) or '-'} |")
    lines.extend(["", "## Document Check", "", "| Document | OK | Size |", "| --- | ---: | ---: |"])
    for row in experiment["doc_status"]:
        lines.append(f"| `{row['name']}` | {row['ok']} | {row['size']} |")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run final LinearAXIOM consistency checks.")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v24_final_consistency_check")
    parser.add_argument("--experiment-id", default="linear_axiom_v24_final_consistency_check")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.project_root)
    runs_root = root / "axiom/runs"
    run_status = [run_artifact_status(runs_root, run_name) for run_name in REQUIRED_RUNS]
    docs = [doc_status(root, doc_name) for doc_name in REQUIRED_DOCS]
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "run_status": run_status,
        "doc_status": docs,
        "run_count": len(run_status),
        "failed_run_count": sum(1 for row in run_status if not row["ok"]),
        "doc_count": len(docs),
        "failed_doc_count": sum(1 for row in docs if not row["ok"]),
        "key_metrics": extract_key_metrics(root),
    }
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    write_jsonl(output_dir / "rows.jsonl", run_status + docs)
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
