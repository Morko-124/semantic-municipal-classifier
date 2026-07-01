# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from semantic_runtime.signal_extractor import StanzaCache, extract_signals


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--asunto-col", default="Asunto")
    ap.add_argument("--cache-path", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args=ap.parse_args()
    df=pd.read_csv(args.input, dtype=str, encoding_errors="ignore") if not args.input.lower().endswith((".xlsx",".xls")) else pd.read_excel(args.input, dtype=str)
    if args.limit: df=df.head(args.limit)
    cache_path=Path(args.cache_path) if args.cache_path else Path(args.models_dir)/"cache"/"stanza_cache.jsonl"
    cache=StanzaCache(cache_path)
    seen=set(); n=0
    for val in df.get(args.asunto_col, pd.Series([], dtype=str)).fillna(""):
        text=str(val)
        if not text.strip(): continue
        sig=extract_signals(text, use_stanza=True, cache=cache)
        if sig.asunto_norm not in seen:
            seen.add(sig.asunto_norm); n+=1
            if n % 1000 == 0: print(f"cacheados {n}")
    print(f"[OK] cache={cache_path} unique={n}")

if __name__ == "__main__":
    main()
