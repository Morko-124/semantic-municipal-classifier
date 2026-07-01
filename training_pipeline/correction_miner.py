# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd

from semantic_runtime.normalizer import norm_text, tokenize, ngrams


def mine_corrections(prod_file: str, audit_file: str, out_dir: str) -> Dict[str, str]:
    prod = pd.read_csv(prod_file, dtype=str, encoding_errors="ignore")
    audit = pd.read_csv(audit_file, dtype=str, encoding_errors="ignore")
    n = min(len(prod), len(audit))
    prod = prod.head(n).copy()
    audit = audit.head(n).copy()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    wrong_terms = []
    new_phrases = []
    for i in range(n):
        pr = prod.iloc[i]
        ar = audit.iloc[i]
        pcat, psub = str(pr.get("categoria_final", "") or ""), str(pr.get("subcategoria_final", "") or "")
        acat, asub = str(ar.get("categoria_final", "") or ""), str(ar.get("subcategoria_final", "") or "")
        if pcat == acat and psub == asub:
            continue
        asunto = str(ar.get("Asunto", pr.get("Asunto", "")) or "")
        toks = tokenize(asunto)
        phrases = ngrams(toks, 2, 5)
        rows.append({"idx": i, "asunto": asunto, "pred_categoria": pcat, "pred_subcategoria": psub, "correct_categoria": acat, "correct_subcategoria": asub, "tokens": " | ".join(toks), "phrases": " | ".join(phrases)})
        for t in toks:
            wrong_terms.append({"term": t, "wrong_pair": f"{pcat}|{psub}", "correct_pair": f"{acat}|{asub}", "action": "review_demote_or_negative"})
        for p in phrases:
            new_phrases.append({"phrase": p, "correct_pair": f"{acat}|{asub}", "action": "review_promote_if_discriminative"})
    pd.DataFrame(rows).to_csv(out/"correction_delta.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(wrong_terms).to_csv(out/"wrong_positive_terms_candidates.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(new_phrases).to_csv(out/"new_phrase_candidates.csv", index=False, encoding="utf-8-sig")
    return {"delta": str(out/"correction_delta.csv"), "wrong_terms": str(out/"wrong_positive_terms_candidates.csv"), "new_phrases": str(out/"new_phrase_candidates.csv")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-file", required=True)
    ap.add_argument("--audit-file", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    print(mine_corrections(args.prod_file, args.audit_file, args.out_dir))

if __name__ == "__main__":
    main()
