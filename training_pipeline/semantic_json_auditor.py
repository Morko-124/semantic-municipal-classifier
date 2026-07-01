# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd

from semantic_runtime.context_index import ContextIndex, sanitize_context


def audit_context_dir(context_dir: str, out_dir: str, apply_approved: bool = False):
    ctx = ContextIndex.from_dir(context_dir)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    clean_dir = out / "context_json_seed_sanitized"
    clean_dir.mkdir(parents=True, exist_ok=True)
    for c in ctx.contexts:
        issues = []
        if c.is_default and (c.strong_phrases or c.support_tokens or c.support_phrases):
            issues.append("default_has_positive_terms")
        if not c.is_default and not c.required_any and not c.strong_phrases and not c.positive_triggers:
            issues.append("specific_without_required_or_strong_evidence")
        if any("bot" in x or "mesa" in x for x in c.strong_phrases + c.support_phrases + c.support_tokens):
            issues.append("bot_or_flow_in_positive_terms")
        rows.append({
            "file": c.source_file, "categoria": c.categoria, "subcategoria": c.subcategoria, "is_default": c.is_default,
            "required_any": " | ".join(c.required_any), "strong_phrases": " | ".join(c.strong_phrases[:20]),
            "support_tokens": " | ".join(c.support_tokens[:20]), "negative": " | ".join((c.negative_phrases+c.negative_tokens+c.confusores)[:20]),
            "issues": " | ".join(issues), "status": "WARN" if issues else "OK"
        })
        (clean_dir / c.source_file).write_text(json.dumps(c.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out/"semantic_json_audit_report.csv", index=False, encoding="utf-8-sig")
    (out/"context_runtime_index.json").write_text(json.dumps([c.to_dict() for c in ctx.contexts], ensure_ascii=False, indent=2), encoding="utf-8")
    if apply_approved:
        target = Path(context_dir)
        backup = target.parent / (target.name + "_RAW_BACKUP")
        if not backup.exists():
            import shutil
            shutil.copytree(target, backup)
        for p in clean_dir.glob("*.json"):
            (target/p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    return out/"semantic_json_audit_report.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--apply-approved", action="store_true")
    args = ap.parse_args()
    print(audit_context_dir(args.context_dir, args.out_dir, args.apply_approved))

if __name__ == "__main__":
    main()
