# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path, dtype=str)
    return pd.read_csv(path, dtype=str, encoding_errors="ignore")


def _dedupe(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if mode == "none":
        return df
    if mode == "exact":
        return df.drop_duplicates()
    if mode == "case_id" and "Caso: #" in df.columns:
        return df.drop_duplicates(subset=["Caso: #"], keep="last")
    return df.drop_duplicates()


def prepare_training_master(
    input_path: str | Path,
    taxonomy_path: str | Path,
    out_dir: str | Path,
    tipo_direct_csv: str | Path | None = None,
    dedupe_mode: str = "exact",
) -> dict[str, str | int]:
    """Build small, sanitized training artifacts for the public demo.

    The private project used a larger supervised learning backend. This public
    version keeps the interface recruiters need to understand the workflow:
    ingest corrected rows, validate taxonomy labels, dedupe, and export compact
    training tables that can feed a downstream model outside the repository.
    """

    input_path = Path(input_path)
    taxonomy_path = Path(taxonomy_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = _read_table(input_path).fillna("")
    taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))
    valid_categories = set(taxonomy.keys())

    if "categoria_final" in df.columns:
        df = df[df["categoria_final"].isin(valid_categories)].copy()

    df = _dedupe(df, dedupe_mode)

    clean_path = out_dir / "training_master_clean.csv"
    balanced_path = out_dir / "training_master_balanced.csv"
    semantic_path = out_dir / "training_master_semantic.csv"
    report_path = out_dir / "training_master_report.json"

    df.to_csv(clean_path, index=False, encoding="utf-8-sig")

    if {"categoria_final", "subcategoria_final"}.issubset(df.columns):
        balanced = (
            df.groupby(["categoria_final", "subcategoria_final"], group_keys=False)
            .apply(lambda g: g.head(min(len(g), 250)))
            .reset_index(drop=True)
        )
    else:
        balanced = df.copy()
    balanced.to_csv(balanced_path, index=False, encoding="utf-8-sig")

    semantic_cols = [c for c in ["Asunto", "Caso: Etiquetas", "Tipo", "Grupo", "categoria_final", "subcategoria_final"] if c in df.columns]
    df[semantic_cols].to_csv(semantic_path, index=False, encoding="utf-8-sig")

    report = {
        "rows_clean": int(len(df)),
        "rows_balanced": int(len(balanced)),
        "tipo_direct_csv": str(tipo_direct_csv or ""),
        "outputs": {
            "clean": str(clean_path),
            "balanced": str(balanced_path),
            "semantic": str(semantic_path),
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**report, "report": str(report_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare sanitized training tables for the public classifier demo.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--taxonomy-path", required=True)
    parser.add_argument("--tipo-direct-csv", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--dedupe-mode", default="exact", choices=["exact", "case_id", "none"])
    args = parser.parse_args()

    print(prepare_training_master(
        input_path=args.input,
        taxonomy_path=args.taxonomy_path,
        tipo_direct_csv=args.tipo_direct_csv,
        out_dir=args.out_dir,
        dedupe_mode=args.dedupe_mode,
    ))


if __name__ == "__main__":
    main()
