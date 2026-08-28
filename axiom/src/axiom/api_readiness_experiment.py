from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


CHECKS = {
    "upstage_document_parse": {
        "required_env": "UPSTAGE_API_KEY",
        "capability": "Document Parse / OCR API comparison",
        "reason_if_missing": "Cannot call Upstage Document Parse without an API key.",
    },
    "upstage_solar": {
        "required_env": "UPSTAGE_API_KEY",
        "capability": "Solar API model comparison",
        "reason_if_missing": "Cannot call Solar API without an Upstage API key.",
    },
    "openai_baseline": {
        "required_env": "OPENAI_API_KEY",
        "capability": "External frontier/API model baseline",
        "reason_if_missing": "Cannot call OpenAI API without an API key.",
    },
}


def redact_status(env_name: str) -> str:
    return "available" if os.environ.get(env_name) else "missing"


def markdown_summary(experiment: dict[str, Any]) -> str:
    lines = [
        f"# {experiment['experiment_id']}",
        "",
        f"- Created at: `{experiment['created_at']}`",
        f"- Runner: `{experiment['runner']}`",
        "",
        "| Check | Capability | Required env | Status | Note |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in experiment["checks"]:
        lines.append(
            f"| {row['name']} | {row['capability']} | `{row['required_env']}` | {row['status']} | {row['note']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This run intentionally records whether external Upstage/Solar/OpenAI comparisons can be executed in the current environment. Missing keys are treated as blocked external experiments, not as local pipeline failures.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check readiness for external API model/parser comparisons.")
    parser.add_argument("--output-dir", default="axiom/runs/linear_axiom_v40_external_api_readiness")
    parser.add_argument("--experiment-id", default="linear_axiom_v40_external_api_readiness")
    parser.add_argument("--runner", default="local")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checks = []
    for name, spec in CHECKS.items():
        status = redact_status(spec["required_env"])
        checks.append(
            {
                "name": name,
                "capability": spec["capability"],
                "required_env": spec["required_env"],
                "status": status,
                "note": "ready" if status == "available" else spec["reason_if_missing"],
            }
        )
    experiment = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "runner": args.runner,
        "checks": checks,
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.md").write_text(markdown_summary(experiment), encoding="utf-8")
    (output_dir / "rows.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in checks) + "\n",
        encoding="utf-8",
    )
    print(markdown_summary(experiment))


if __name__ == "__main__":
    main()
