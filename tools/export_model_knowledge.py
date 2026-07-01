# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from semantic_runtime.context_index import ContextIndex


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--context-dir", required=True)
    ap.add_argument("--out", required=True)
    args=ap.parse_args()
    idx=ContextIndex.from_dir(args.context_dir)
    rows=[]
    for c in idx.contexts:
        rows.append(c.to_dict())
    pd.DataFrame(rows).to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"[OK] {args.out}")
if __name__ == "__main__": main()
