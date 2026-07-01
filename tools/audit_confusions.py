# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--prod-file", required=True)
    ap.add_argument("--audit-file", required=True)
    ap.add_argument("--out-dir", required=True)
    args=ap.parse_args()
    prod=pd.read_csv(args.prod_file, dtype=str, encoding_errors="ignore")
    audit=pd.read_csv(args.audit_file, dtype=str, encoding_errors="ignore")
    n=min(len(prod),len(audit)); prod=prod.head(n); audit=audit.head(n)
    out=Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows=[]
    for i in range(n):
        pc=f"{prod.iloc[i].get('categoria_final','')}|{prod.iloc[i].get('subcategoria_final','')}"
        ac=f"{audit.iloc[i].get('categoria_final','')}|{audit.iloc[i].get('subcategoria_final','')}"
        if pc!=ac: rows.append({"pred":pc,"correct":ac,"asunto":audit.iloc[i].get("Asunto", prod.iloc[i].get("Asunto", ""))})
    df=pd.DataFrame(rows)
    df.to_csv(out/"confusion_examples.csv", index=False, encoding="utf-8-sig")
    if not df.empty:
        df.groupby(["pred","correct"]).size().reset_index(name="rows").sort_values("rows", ascending=False).to_csv(out/"confusion_matrix_pairs.csv", index=False, encoding="utf-8-sig")
    print(f"[OK] {out}")
if __name__ == "__main__": main()
