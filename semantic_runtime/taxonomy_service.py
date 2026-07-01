# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_HINTS = [
    "Vacío / sin información", "Consulta de trámites", "Consulta", "Consultas", "Consulta (D/R)",
    "Consulta (C/E)", "Consultas (C)", "Consulta general (PP)", "Consultas generales de educación",
    "Zoonosis (Consultas)", "No Específica"
]

# ----
# Servicio de taxonomía.
# Valida categorías/subcategorías
# y resuelve defaults seguros.
# ----
@dataclass
class TaxonomyService:
    taxonomy: Dict[str, List[str]]
    defaults: Dict[str, str]

    @classmethod
    def load(cls, taxonomy_path: str | Path) -> "TaxonomyService":
        path = Path(taxonomy_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        defaults = {cat: cls.infer_default(cat, subs) for cat, subs in data.items()}
        return cls(data, defaults)

    @staticmethod
    def infer_default(cat: str, subs: List[str]) -> str:
        for hint in DEFAULT_HINTS:
            for sub in subs:
                if sub.lower() == hint.lower():
                    return sub
        for sub in subs:
            if "vacio" in sub.lower() or "vacío" in sub.lower() or "consulta" in sub.lower():
                return sub
        return subs[0] if subs else ""

    def categories(self) -> List[str]:
        return list(self.taxonomy.keys())

    def subcategories(self, category: str) -> List[str]:
        return list(self.taxonomy.get(category, []))

    def default_subcategory(self, category: str) -> str:
        return self.defaults.get(category, self.subcategories(category)[0] if self.subcategories(category) else "")

    def valid_pair(self, category: str, subcategory: str) -> bool:
        return subcategory in self.taxonomy.get(category, [])


    def canonical_category(self, category: str) -> Optional[str]:
        wanted = (category or "").strip().lower()
        if not wanted:
            return None
        for cat in self.taxonomy.keys():
            if cat.lower() == wanted:
                return cat
        # Comparación normalizada sin acentos. Import local para evitar ciclo fuerte.
        from .normalizer import norm_text
        n = norm_text(category)
        for cat in self.taxonomy.keys():
            if norm_text(cat) == n:
                return cat
        return None

    def canonical_subcategory(self, category: str, subcategory: str) -> Optional[str]:
        cat = self.canonical_category(category) or category
        wanted = (subcategory or "").strip().lower()
        if not wanted:
            return None
        for sub in self.taxonomy.get(cat, []):
            if sub.lower() == wanted:
                return sub
        from .normalizer import norm_text
        n = norm_text(subcategory)
        for sub in self.taxonomy.get(cat, []):
            if norm_text(sub) == n:
                return sub
        return None

    def canonical_pair(self, category: str, subcategory: str) -> Tuple[str, str]:
        cat = self.canonical_category(category) or (category or "")
        sub = self.canonical_subcategory(cat, subcategory) or (subcategory or "")
        return cat, sub

    def find_category_for_subcategory_norm(self, subcategory: str) -> Optional[str]:
        from .normalizer import norm_text
        n = norm_text(subcategory)
        for cat, subs in self.taxonomy.items():
            for sub in subs:
                if norm_text(sub) == n:
                    return cat
        return None

    def find_category_for_subcategory(self, subcategory: str) -> Optional[str]:
        for cat, subs in self.taxonomy.items():
            if subcategory in subs:
                return cat
        return None
