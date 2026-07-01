# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Tuple
import pandas as pd

from semantic_runtime.normalizer import tokenize, ngrams, norm_text, GENERIC_WORDS


def mine_triggers(input_file: str, out_dir: str, min_count: int = 3, min_lift: float = 3.0, min_precision: float = 0.78):
    df = pd.read_csv(input_file, dtype=str, encoding_errors="ignore")
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    term_pair_counts = Counter()
    term_counts = Counter()
    pair_counts = Counter()
    for _, r in df.iterrows():
        cat = str(r.get("categoria_final", r.get("Categoria", "")) or "")
        sub = str(r.get("subcategoria_final", r.get("Subcategoria", "")) or "")
        pair = f"{cat}|{sub}"
        asunto = str(r.get("Asunto", "") or "")
        toks = tokenize(asunto)
        terms = set([t for t in toks if t not in GENERIC_WORDS and len(t) > 2] + ngrams(toks, 2, 5))
        pair_counts[pair] += 1
        for term in terms:
            term_counts[term] += 1
            term_pair_counts[(term, pair)] += 1
    rows = []
    for (term, pair), cnt in term_pair_counts.items():
        if cnt < min_count: continue
        precision = cnt / max(term_counts[term], 1)
        base = pair_counts[pair] / max(len(df), 1)
        lift = precision / max(base, 1e-9)
        status = "strong_trigger" if precision >= min_precision and lift >= min_lift else "support_or_confusor"
        rows.append({"term": term, "pair": pair, "count_in_pair": cnt, "count_global": term_counts[term], "precision": precision, "lift_vs_base": lift, "status": status})
    pd.DataFrame(rows).sort_values(["status","precision","lift_vs_base"], ascending=[True, False, False]).to_csv(out/"trigger_mining_report.csv", index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--min-lift", type=float, default=3.0)
    ap.add_argument("--min-precision", type=float, default=0.78)
    args = ap.parse_args()
    mine_triggers(args.input, args.out_dir, args.min_count, args.min_lift, args.min_precision)

if __name__ == "__main__":
    main()
