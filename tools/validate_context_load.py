# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from semantic_runtime.context_index import ContextIndex
from semantic_runtime.taxonomy_service import TaxonomyService


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context-dir", required=True)
    ap.add_argument("--taxonomy-path", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--expected-min", type=int, default=185)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    taxonomy = TaxonomyService.load(args.taxonomy_path)
    idx = ContextIndex.from_dir(args.context_dir)
    rows=[]
    for c in idx.contexts:
        status="OK"; issues=[]
        if not taxonomy.valid_pair(c.categoria, c.subcategoria):
            status="FAIL"; issues.append("invalid_taxonomy_pair")
        if c.is_default and (c.strong_phrases or c.support_tokens):
            status="WARN"; issues.append("default_has_positive_terms_after_sanitize")
        if not c.is_default and not (c.required_any or c.strong_phrases or c.positive_triggers):
            status="WARN"; issues.append("specific_context_weak")
        rows.append({"file": c.source_file, "categoria": c.categoria, "subcategoria": c.subcategoria, "status": status, "issues": " | ".join(issues), "required_any": " | ".join(c.required_any[:10])})
    df=pd.DataFrame(rows)
    df.to_csv(out/"context_load_validation_report.csv", index=False, encoding="utf-8-sig")
    summary={"contexts_loaded": len(idx.contexts), "expected_min": args.expected_min, "ok": int((df.status=="OK").sum()) if not df.empty else 0, "warn": int((df.status=="WARN").sum()) if not df.empty else 0, "fail": int((df.status=="FAIL").sum()) if not df.empty else 0}
    (out/"validation_summary.json").write_text(__import__('json').dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary)
    if summary["contexts_loaded"] < args.expected_min or summary["fail"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
