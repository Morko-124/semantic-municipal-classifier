# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_runtime.subject_memory import SubjectMemoryIndex


def build_subject_memory(
    master: str,
    out_path: str,
    audit_dir: str | None = None,
    *,
    min_real_exact_count: int = 30,
    min_exact_count: int = 30,
    min_real_trigger_count: int = 8,
    min_trigger_count: int = 12,
    min_synthetic_backoff_count: int = 40,
) -> None:
    idx, audit = SubjectMemoryIndex.build_from_master(
        master,
        min_real_exact_count=min_real_exact_count,
        min_exact_count=min_exact_count,
        min_real_trigger_count=min_real_trigger_count,
        min_trigger_count=min_trigger_count,
        min_synthetic_backoff_count=min_synthetic_backoff_count,
    )
    idx.save(out_path)
    if audit_dir:
        out = Path(audit_dir)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(audit.get("exact", [])).to_csv(out / "subject_memory_exact_audit.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(audit.get("triggers", [])).to_csv(out / "subject_memory_trigger_audit.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(audit.get("rejected_exact", [])).to_csv(out / "subject_memory_rejected_exact.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(audit.get("rejected_triggers", [])).to_csv(out / "subject_memory_rejected_triggers.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame([idx.metadata]).to_csv(out / "subject_memory_summary.csv", index=False, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser(description="Mina memoria semántica determinística segura desde training_master_demo.csv")
    ap.add_argument("--master", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--audit-dir", default=None)
    ap.add_argument("--min-real-exact-count", type=int, default=30)
    ap.add_argument("--min-exact-count", type=int, default=30)
    ap.add_argument("--min-real-trigger-count", type=int, default=8)
    ap.add_argument("--min-trigger-count", type=int, default=12)
    ap.add_argument("--min-synthetic-backoff-count", type=int, default=40)
    args = ap.parse_args()
    build_subject_memory(
        args.master,
        args.out,
        args.audit_dir,
        min_real_exact_count=args.min_real_exact_count,
        min_exact_count=args.min_exact_count,
        min_real_trigger_count=args.min_real_trigger_count,
        min_trigger_count=args.min_trigger_count,
        min_synthetic_backoff_count=args.min_synthetic_backoff_count,
    )
    print(f"[OK] subject memory: {args.out}")


if __name__ == "__main__":
    main()
