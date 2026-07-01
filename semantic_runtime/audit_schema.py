# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from typing import Any


def dumps(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, default=lambda o: getattr(o, "to_dict", lambda: str(o))())
    except Exception:
        return str(obj)
