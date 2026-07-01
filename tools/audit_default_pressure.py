# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--audit-file", required=True)
    ap.add_argument("--out-dir", required=True)
    args=ap.parse_args()
    df=pd.read_csv(args.audit_file, dtype=str, encoding_errors="ignore")
    out=Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    grp=df.groupby(["categoria_final","subcategoria_final","subcategoria_source"], dropna=False).size().reset_index(name="rows").sort_values("rows", ascending=False)
    grp.to_csv(out/"default_pressure_by_source.csv", index=False, encoding="utf-8-sig")
    if "subcategoria_conflict_flags" in df.columns:
        flags=df["subcategoria_conflict_flags"].fillna("").str.split(" | ").explode().value_counts().reset_index()
        flags.columns=["flag","rows"]
        flags.to_csv(out/"subcategory_flags_frequency.csv", index=False, encoding="utf-8-sig")
    print(f"[OK] {out}")
if __name__ == "__main__": main()
