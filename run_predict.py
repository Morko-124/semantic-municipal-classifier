# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import time
from semantic_runtime.pipeline import LabelingPipeline


# ----
# Helper chico de consola.
# Convierte segundos crudos en
# una lectura humana para logs.
# ----
def _fmt_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds or 0.0))
    if seconds < 60:
        return f"{seconds:0.1f}s"
    minutes, sec = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m {sec:02d}s"


# ----
# Entrada principal del script.
# Lee argumentos, arma el pipeline
# y ejecuta la predicción por archivo.
# ----
def main():
    ap = argparse.ArgumentParser(description="Predictor V4: categoría sin Stanza; subcategoría semántica con JSONs auditados.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--taxonomy-path", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--prod-output", required=True)
    ap.add_argument("--audit-output", default=None)
    ap.add_argument("--tipo-direct-csv", default=None)
    ap.add_argument("--context-dir", default=None)
    ap.add_argument("--config-path", default=None)
    ap.add_argument("--stanza-cache-path", default=None)
    ap.add_argument("--subject-memory-path", default=None, help="JSON de memoria de Asunto. Default: <models-dir>/subject_memory/subject_memory_index.json")
    ap.add_argument("--use-stanza-nlp", action="store_true")
    ap.add_argument("--no-stanza-nlp", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-progress", action="store_true", help="Desactiva barra de carga/timers.")
    ap.add_argument("--progress-every", type=int, default=25, help="Cada cuántas filas refrescar cat/subcat/timers en la barra.")
    args = ap.parse_args()

    started = time.perf_counter()
    use_stanza = bool(args.use_stanza_nlp) and not args.no_stanza_nlp
    show_progress = not bool(args.no_progress)

    if show_progress:
        print("========== RUN PREDICT V4 ==========")
        print(f"Input:        {args.input}")
        print(f"Models dir:   {args.models_dir}")
        print(f"Context dir:  {args.context_dir or '<models-dir>/subcategory_rework/data/context_json_seed'}")
        print(f"Subject mem:  {args.subject_memory_path or '<models-dir>/subject_memory/subject_memory_index.json'}")
        print(f"Prod output:  {args.prod_output}")
        if args.audit_output:
            print(f"Audit output: {args.audit_output}")
        print(f"Stanza:       {'ON' if use_stanza else 'OFF'}")
        if args.limit:
            print(f"Limit:        {args.limit:,}")
        print("====================================")
        print("[STAGE] Inicializando pipeline...", flush=True)

    t0 = time.perf_counter()
    pipe = LabelingPipeline(
        taxonomy_path=args.taxonomy_path,
        models_dir=args.models_dir,
        tipo_direct_csv=args.tipo_direct_csv,
        config_path=args.config_path,
        context_dir=args.context_dir,
        stanza_cache_path=args.stanza_cache_path,
        use_stanza=use_stanza,
        subject_memory_path=args.subject_memory_path,
    )
    if show_progress:
        print(f"[TIMER] inicializacion_pipeline: {_fmt_seconds(time.perf_counter() - t0)}", flush=True)

    pipe.predict_file(
        args.input,
        args.prod_output,
        args.audit_output,
        limit=args.limit,
        progress=show_progress,
        progress_every=args.progress_every,
    )

    print(f"[OK] prod: {args.prod_output}")
    if args.audit_output:
        print(f"[OK] audit: {args.audit_output}")
    if show_progress:
        print(f"[TIMER] script_total: {_fmt_seconds(time.perf_counter() - started)}", flush=True)


if __name__ == "__main__":
    main()
