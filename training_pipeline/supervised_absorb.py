# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from .correction_miner import mine_corrections


def main() -> None:
    parser = argparse.ArgumentParser(description="Absorb reviewed corrections into a sanitized training loop.")
    parser.add_argument("--prod-file", required=True)
    parser.add_argument("--audit-file", required=True)
    parser.add_argument("--taxonomy-path", required=True)
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--tipo-direct-csv", default=None)
    parser.add_argument("--training-master", default="training_master_demo.csv")
    parser.add_argument("--apply-reviewed-corrections", action="store_true")
    parser.add_argument("--mine-corrections", action="store_true")
    parser.add_argument("--mine-triggers", action="store_true")
    parser.add_argument("--mine-flow", action="store_true")
    parser.add_argument("--rebuild-derived", action="store_true")
    parser.add_argument("--retrain-plan", action="store_true")
    args = parser.parse_args()

    out = Path(args.models_dir) / "analysis" / "supervised_absorb_public"
    out.mkdir(parents=True, exist_ok=True)

    prod = pd.read_csv(args.prod_file, dtype=str, encoding_errors="ignore")
    audit = pd.read_csv(args.audit_file, dtype=str, encoding_errors="ignore")
    n = min(len(prod), len(audit))
    diffs = audit.head(n).copy()
    mask = (
        prod.head(n).get("categoria_final", "") != audit.head(n).get("categoria_final", "")
    ) | (
        prod.head(n).get("subcategoria_final", "") != audit.head(n).get("subcategoria_final", "")
    )
    valid = diffs.loc[mask].copy()
    corrections_path = out / "reviewed_corrections_to_absorb.csv"
    valid.to_csv(corrections_path, index=False, encoding="utf-8-sig")
    print(f"Correcciones detectadas: {len(valid)}")

    if args.apply_reviewed_corrections:
        training_master = Path(args.training_master)
        if not training_master.exists():
            print(f"[WARN] training master not found: {training_master}. Reports were generated only.")
        else:
            current = pd.read_csv(training_master, dtype=str, encoding_errors="ignore")
            combined = pd.concat([current, valid], ignore_index=True)
            before = len(combined)
            combined = combined.drop_duplicates()
            combined.to_csv(training_master, index=False, encoding="utf-8-sig")
            print(f"Training master updated: {len(current)} -> {len(combined)}; removed {before - len(combined)} duplicates")

    if args.mine_corrections:
        print(mine_corrections(args.prod_file, args.audit_file, out / "correction_mining"))
    if args.mine_triggers:
        subprocess.check_call([sys.executable, "-m", "training_pipeline.trigger_miner", "--input", str(corrections_path), "--out-dir", str(out / "trigger_mining")])
    if args.mine_flow:
        subprocess.check_call([sys.executable, "-m", "training_pipeline.flow_signal_miner", "--input", str(corrections_path), "--out-dir", str(out / "flow_mining")])
    if args.rebuild_derived:
        subprocess.check_call([
            sys.executable, "-m", "training_pipeline.prepare_master",
            "--input", args.training_master,
            "--taxonomy-path", args.taxonomy_path,
            "--tipo-direct-csv", args.tipo_direct_csv or "",
            "--out-dir", args.models_dir,
        ])
    if args.retrain_plan:
        subprocess.check_call([
            sys.executable, "-m", "training_pipeline.retrain_pipeline",
            "--models-dir", args.models_dir,
            "--taxonomy-path", args.taxonomy_path,
            "--tipo-direct-csv", args.tipo_direct_csv or "",
            "--dry-run",
        ])


if __name__ == "__main__":
    main()
