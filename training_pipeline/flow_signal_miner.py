# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import pandas as pd

from semantic_runtime.normalizer import split_flow, norm_text, is_generic_flow_step


def mine_flow(input_file: str, out_dir: str, min_count: int = 10):
    df = pd.read_csv(input_file, dtype=str, encoding_errors="ignore")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    global_counts = Counter()
    for _, r in df.iterrows():
        cat = str(r.get("categoria_final", "") or "")
        sub = str(r.get("subcategoria_final", "") or "")
        pair = f"{cat}|{sub}"
        for step in split_flow(r.get("Caso: Etiquetas", "")):
            n = norm_text(step)
            if not n: continue
            global_counts[n] += 1
            counts[(n, pair)] += 1
    rows = []
    for (step, pair), cnt in counts.items():
        if cnt < min_count: continue
        purity = cnt / max(global_counts[step], 1)
        if is_generic_flow_step(step):
            kind = "generic_navigation_ignore"
        elif purity >= 0.88:
            kind = "subcategory_specific_candidate"
        elif purity >= 0.72:
            kind = "category_domain_candidate"
        else:
            kind = "weak_or_mixed"
        rows.append({"flow_step": step, "pair": pair, "count": cnt, "global_count": global_counts[step], "purity": purity, "kind": kind})
    pd.DataFrame(rows).sort_values(["kind","purity","count"], ascending=[True, False, False]).to_csv(out/"flow_signal_mining_report.csv", index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-count", type=int, default=10)
    args = ap.parse_args()
    mine_flow(args.input, args.out_dir, args.min_count)

if __name__ == "__main__":
    main()
