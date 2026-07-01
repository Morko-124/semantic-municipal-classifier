#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audita context_json_seed generado por retrain_pipeline.

Uso:
  python tools/audit_context_json_seed.py \
    --context-dir private_artifacts/subcategory_rework/data/context_json_seed \
    --out-dir artifacts/context_seed_audit
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

import pandas as pd

BAD_TERMS = {
    "saber", "tengo", "estoy", "queria", "quería", "municipio", "municipalidad",
    "porque", "mejor", "consultar", "consulta", "necesito", "quiero", "quisiera",
    "buen", "buenos", "buenas", "dias", "días", "gracias", "assistants", "assistant",
    "enviado", "audio", "imagen", "asistente virtual", "bot", "productivo", "nuevo",
}
BAD_PHRASES = {
    "tengo que", "del municipio", "estoy con", "me pasa que", "queria saber",
    "quería saber", "queria consultar", "quería consultar", "necesito saber",
    "buenos dias", "buen día", "buen dia", "ha enviado un audio", "ha enviado una imagen",
    "usted esta chateando con", "usted está chateando con", "con turno o directo",
    "online o presencial", "mail o telefono", "mail o teléfono", "de antemano",
    "ando ", "viendo ", "sobre ", " arranca", "queda cerca", "pasan data",
}


def norm(s: Any) -> str:
    import unicodedata
    s = "" if s is None else str(s)
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s).strip().lower()


def as_list(x: Any) -> List[str]:
    if not x:
        return []
    if isinstance(x, list):
        return [str(i) for i in x if str(i).strip()]
    if isinstance(x, dict):
        out: List[str] = []
        for v in x.values():
            out.extend(as_list(v))
        return out
    return [str(x)]


def collect_terms(obj: Dict[str, Any]) -> Dict[str, List[str]]:
    out = {
        "core_tokens": as_list((obj.get("semantic_core") or {}).get("tokens")),
        "core_phrases": as_list((obj.get("semantic_core") or {}).get("phrases")),
        "support_tokens": as_list((obj.get("semantic_support") or {}).get("tokens")),
        "support_phrases": as_list((obj.get("semantic_support") or {}).get("phrases")),
        "negative_tokens": as_list((obj.get("negative_semantic") or {}).get("tokens")),
        "negative_phrases": as_list((obj.get("negative_semantic") or {}).get("phrases")),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--context-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    ctx_dir = Path(args.context_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    term_counter = Counter()
    phrase_counter = Counter()
    cat_summary = defaultdict(lambda: Counter())

    for p in sorted(ctx_dir.glob("*.json")):
        if p.name.startswith("context_catalog"):
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        cat = str(obj.get("categoria", ""))
        sub = str(obj.get("subcategoria", ""))
        terms = collect_terms(obj)
        bad_terms = []
        bad_phrases = []
        for key, vals in terms.items():
            for v in vals:
                nv = norm(v)
                if not nv:
                    continue
                if "token" in key:
                    if nv in BAD_TERMS:
                        bad_terms.append(f"{key}:{v}")
                        term_counter[nv] += 1
                else:
                    if nv in BAD_PHRASES or any(bp in nv for bp in BAD_PHRASES):
                        bad_phrases.append(f"{key}:{v}")
                        phrase_counter[nv] += 1
        meta = obj.get("metadata", {}) if isinstance(obj.get("metadata"), dict) else {}
        origin_counts = meta.get("data_origin_counts", {}) if isinstance(meta.get("data_origin_counts"), dict) else {}
        mining_audit = meta.get("mining_audit", {}) if isinstance(meta.get("mining_audit"), dict) else {}
        synthetic_only_flags = int(mining_audit.get("rejected_synthetic_only_tokens", 0) or 0) + int(mining_audit.get("rejected_synthetic_only_phrases", 0) or 0)
        severity = "OK"
        if bad_terms or bad_phrases:
            severity = "WARN"
        if len(bad_terms) + len(bad_phrases) >= 3:
            severity = "CRITICAL"
        rows.append({
            "file": p.name,
            "categoria": cat,
            "subcategoria": sub,
            "severity": severity,
            "bad_term_count": len(bad_terms),
            "bad_phrase_count": len(bad_phrases),
            "bad_terms": " | ".join(bad_terms[:20]),
            "bad_phrases": " | ".join(bad_phrases[:20]),
            "core_tokens": len(terms["core_tokens"]),
            "core_phrases": len(terms["core_phrases"]),
            "support_tokens": len(terms["support_tokens"]),
            "support_phrases": len(terms["support_phrases"]),
            "real_rows": int(origin_counts.get("real", 0) or 0),
            "synthetic_rows": int(origin_counts.get("synthetic", 0) or 0),
            "synthetic_backoff_enabled": bool(meta.get("synthetic_backoff_enabled", False)),
            "synthetic_core_backoff_enabled": bool(meta.get("synthetic_core_backoff_enabled", False)),
            "synthetic_weight_applied": meta.get("synthetic_weight_applied", ""),
            "rejected_synthetic_only_items": synthetic_only_flags,
        })
        cat_summary[cat][severity] += 1

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "json_file_by_file_audit.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"term": k, "json_count": v} for k, v in term_counter.most_common()]).to_csv(out_dir / "json_bad_terms_top.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"phrase": k, "json_count": v} for k, v in phrase_counter.most_common()]).to_csv(out_dir / "json_bad_phrases_top.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"categoria": c, **dict(cnt)} for c, cnt in sorted(cat_summary.items())]).to_csv(out_dir / "json_category_summary.csv", index=False, encoding="utf-8-sig")
    summary = {
        "files": int(len(df)),
        "ok": int((df["severity"] == "OK").sum()) if not df.empty else 0,
        "warn": int((df["severity"] == "WARN").sum()) if not df.empty else 0,
        "critical": int((df["severity"] == "CRITICAL").sum()) if not df.empty else 0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
