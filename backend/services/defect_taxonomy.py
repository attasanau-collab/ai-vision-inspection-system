"""
Shared Defect Taxonomy Registry (Single Source of Truth for Backend).
All models (AI Vision Judge, YOLO, OpenCV, Evidence Fusion, Training Center, Validation)
normalize defect labels through this module. Supports custom classes added via Settings.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

DEFAULT_TAXONOMY: List[Dict[str, str]] = [
    {"code": "CRACK", "label_th": "รอยแตก / ร้าว", "default_severity": "HIGH"},
    {"code": "MISSING_PART", "label_th": "ชิ้นส่วนขาดหาย", "default_severity": "HIGH"},
    {"code": "SCRATCH", "label_th": "รอยขีดข่วน", "default_severity": "MEDIUM"},
    {"code": "DEFORMATION", "label_th": "เสียรูป / บุบ / บิดงอ", "default_severity": "HIGH"},
    {"code": "HOLE_MISALIGNMENT", "label_th": "รู/ตำแหน่งเยื้องศูนย์", "default_severity": "MEDIUM"},
    {"code": "ASSEMBLY_MISSING", "label_th": "ประกอบไม่ครบ", "default_severity": "HIGH"},
    {"code": "CORROSION_SURFACE", "label_th": "สนิม / ผิวผิดปกติ / คราบ", "default_severity": "MEDIUM"},
    {"code": "OTHER_DEFECT", "label_th": "ตำหนิอื่นๆ", "default_severity": "MEDIUM"},
]

DEFAULT_CLASS_CODES: List[str] = [item["code"] for item in DEFAULT_TAXONOMY]

_ALIASES: Dict[str, str] = {
    "crack": "CRACK",
    "fracture": "CRACK",
    "broken": "CRACK",
    "missing part": "MISSING_PART",
    "missing_part": "MISSING_PART",
    "incomplete": "MISSING_PART",
    "tear": "MISSING_PART",
    "scratch": "SCRATCH",
    "dent": "DEFORMATION",
    "deformation": "DEFORMATION",
    "bent": "DEFORMATION",
    "warp": "DEFORMATION",
    "misalignment": "HOLE_MISALIGNMENT",
    "hole misalignment": "HOLE_MISALIGNMENT",
    "hole_misalignment": "HOLE_MISALIGNMENT",
    "assembly missing": "ASSEMBLY_MISSING",
    "assembly_missing": "ASSEMBLY_MISSING",
    "corrosion": "CORROSION_SURFACE",
    "surface defect": "CORROSION_SURFACE",
    "surface_defect": "CORROSION_SURFACE",
    "corrosion_surface": "CORROSION_SURFACE",
    "rust": "CORROSION_SURFACE",
    "stain": "CORROSION_SURFACE",
    "other": "OTHER_DEFECT",
    "other_defect": "OTHER_DEFECT",
}


def get_active_taxonomy(settings: Dict[str, Any] | None = None) -> List[str]:
    """Return canonical defect codes including any custom classes saved in Settings."""
    codes = list(DEFAULT_CLASS_CODES)
    if settings and settings.get("defect_classes"):
        raw = settings.get("defect_classes")
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else list(raw)
        except Exception:
            parsed = []
        for item in parsed:
            norm = normalize_defect_code(str(item), allow_custom=True)
            if norm and norm not in codes:
                codes.append(norm)
    return codes


def normalize_defect_code(raw_label: str, allow_custom: bool = True) -> str:
    """Normalize any raw model label into a canonical Shared Defect Taxonomy code."""
    clean = str(raw_label or "").strip()
    if not clean:
        return "OTHER_DEFECT"
    low = clean.lower().replace("-", " ").replace("_", " ").strip()
    if low in _ALIASES:
        return _ALIASES[low]
    upper_snake = clean.upper().replace(" ", "_").replace("-", "_")
    if upper_snake in DEFAULT_CLASS_CODES:
        return upper_snake
    if allow_custom:
        return upper_snake
    return "OTHER_DEFECT"


def is_high_risk_defect(code: str) -> bool:
    norm = normalize_defect_code(code, allow_custom=True)
    return norm in {"CRACK", "MISSING_PART", "DEFORMATION", "ASSEMBLY_MISSING"}
