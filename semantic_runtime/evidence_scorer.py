# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List

from .config import RuntimeConfig
from .context_index import SemanticContext
from .normalizer import contains_phrase, norm_text
from .signal_extractor import SignalBundle

@dataclass
class ScoreResult:
    subcategoria: str
    score: float
    positive: List[str]
    negative: List[str]
    blocked: List[str]
    context_file: str

    def to_dict(self):
        return asdict(self)

# ----
# Motor de puntaje semántico.
# Suma evidencia positiva, resta negativos
# y bloquea candidatos sin requisitos.
# ----
class EvidenceScorer:
    def __init__(self, config: RuntimeConfig | None = None):
        self.config = config or RuntimeConfig.load()
        self.w = self.config.weights

    def score(self, signals: SignalBundle, ctx: SemanticContext, *, tipo: str = "", grupo: str = "", flow_text: str = "") -> ScoreResult:
        score = 0.0
        pos: List[str] = []
        neg: List[str] = []
        blocked: List[str] = []
        text = signals.asunto_norm
        token_set = set(signals.tokens) | set(signals.lemmas)
        phrase_set = set(signals.phrases) | set(signals.entities)

        if ctx.is_default:
            return ScoreResult(ctx.subcategoria, 0.0, [], [], ["default_context_fallback_only"], ctx.source_file)

        # Required evidence: si existe y no matchea nada, bloquea.
        if ctx.required_any:
            matched_required = [p for p in ctx.required_any if contains_phrase(text, norm_text(p)) or norm_text(p) in phrase_set or norm_text(p) in token_set]
            if not matched_required:
                blocked.append("missing_required_any:" + "|".join(ctx.required_any[:8]))
                return ScoreResult(ctx.subcategoria, -999.0, pos, neg, blocked, ctx.source_file)
            for p in matched_required:
                score += self.w.get("required_any", 10.0)
                pos.append(f"required_any:{p}")

        for p in ctx.strong_phrases:
            pn = norm_text(p)
            if contains_phrase(text, pn) or pn in phrase_set:
                score += self.w.get("strong_phrase", 8.0)
                pos.append(f"strong_phrase:{p}")

        for p in ctx.positive_triggers:
            pn = norm_text(p)
            if contains_phrase(text, pn) or pn in phrase_set or pn in token_set:
                score += self.w.get("trigger_positive", 5.0)
                pos.append(f"trigger_positive:{p}")

        for p in ctx.support_phrases:
            pn = norm_text(p)
            if contains_phrase(text, pn) or pn in phrase_set:
                score += self.w.get("support_phrase", 1.0)
                pos.append(f"support_phrase:{p}")

        for t in ctx.support_tokens:
            tn = norm_text(t)
            if tn in token_set:
                score += self.w.get("support_token", 0.25)
                pos.append(f"support_token:{t}")

        # Flow/grupo específico: peso chico y nunca sirve solo si asunto es ruido.
        flow_norm = norm_text(flow_text)
        grupo_norm = norm_text(grupo)
        if not signals.is_noise:
            for p in ctx.flow_specific:
                if norm_text(p) in flow_norm:
                    score += self.w.get("flow_specific", 2.0)
                    pos.append(f"flow_specific:{p}")
            for p in ctx.grupo_specific:
                if norm_text(p) in grupo_norm:
                    score += self.w.get("grupo_specific", 1.0)
                    pos.append(f"grupo_specific:{p}")

        for p in ctx.negative_phrases + ctx.confusores:
            pn = norm_text(p)
            if pn and contains_phrase(text, pn):
                score += self.w.get("negative_phrase", -8.0)
                neg.append(f"negative_phrase:{p}")

        for t in ctx.negative_tokens:
            tn = norm_text(t)
            if tn in token_set:
                score += self.w.get("negative_token", -3.0)
                neg.append(f"negative_token:{t}")

        if not pos and score > 0:
            blocked.append("positive_score_without_evidence")
        return ScoreResult(ctx.subcategoria, score, pos, neg, blocked, ctx.source_file)
