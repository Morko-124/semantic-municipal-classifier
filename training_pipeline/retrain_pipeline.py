# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Documented retraining entrypoint for the public demo.")
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--taxonomy-path", required=True)
    parser.add_argument("--tipo-direct-csv", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Validate paths and write a retraining plan without fitting models.")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    plan = {
        "purpose": "Public portfolio retraining plan",
        "steps": [
            "prepare_training_master",
            "mine_flow_signals",
            "mine_subject_memory_candidates",
            "audit_semantic_contexts",
            "train_category_and_subcategory_models_outside_public_repo",
        ],
        "taxonomy_path": args.taxonomy_path,
        "tipo_direct_csv": args.tipo_direct_csv or "",
        "note": "The public repository ships the orchestration layer and demo rules, not private training data or fitted model artifacts.",
    }

    out = models_dir / "public_retraining_plan.json"
    out.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] retraining plan written: {out}")


if __name__ == "__main__":
    main()
