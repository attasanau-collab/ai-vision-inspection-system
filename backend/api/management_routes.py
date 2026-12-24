"""
Products, Settings, System Status, and 10-Image Model Training API Routes:
- GET/POST/PUT/DELETE /api/products
- GET/POST /api/settings
- GET /api/system/status
- GET/POST/PUT/DELETE /api/training/samples
- POST /api/training/start
- GET /api/training/status
- GET /api/models
- POST /api/models/upload
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from backend.database import (
    TRAINING_DIR,
    WEIGHTS_DIR,
    get_all_rules,
    get_all_settings,
    get_connection,
    utc_now_iso,
)
from backend.services import (
    DEFAULT_TAXONOMY,
    ai_vision_judge,
    get_active_taxonomy,
    opencv_processor,
    patchcore_detector,
    supabase_sync,
    training_service,
    yolo_detector,
)

router = APIRouter(prefix="/api", tags=["management"])


def _hydrate_product(row_dict: Dict[str, Any]) -> Dict[str, Any]:
    d = dict(row_dict)
    d["defect_only_mode"] = bool(d.get("defect_only_mode", 1))
    d["product_category"] = d.get("product_category") or "GENERAL"
    for jkey, outkey, default in (
        ("critical_zones_json", "critical_zones", []),
        ("defect_criteria_json", "defect_criteria", []),
        ("calibration_json", "calibration", {}),
        ("active_models_json", "active_models", {}),
    ):
        try:
            d[outkey] = json.loads(d.get(jkey) or json.dumps(default))
        except Exception:
            d[outkey] = default
    return d


class ProductPayload(BaseModel):
    product_id: str
    part_number: str = ""
    product_name: str
    product_category: str = "GENERAL"
    material: str = ""
    work_order: str = ""
    standard_width_mm: Optional[float] = None
    standard_height_mm: Optional[float] = None
    tolerance_mm: float = 2.0
    pixels_per_mm: float = 0.0
    defect_only_mode: bool = True
    critical_zones: List[Dict[str, Any]] = []
    defect_criteria: List[str] = []
    calibration: Dict[str, Any] = {}
    active_models: Dict[str, Any] = {}
    notes: str = ""


class SettingsPayload(BaseModel):
    settings: Dict[str, Any] = {}
    rules: Optional[Dict[str, str]] = None


class TrainingStartPayload(BaseModel):
    product_id: str = "GENERAL"
    epochs: int = 25
    run_yolo: bool = True


class AnnotationUpdatePayload(BaseModel):
    sample_type: Optional[str] = None
    product_id: Optional[str] = None
    dataset_status: Optional[str] = None
    camera_angle: Optional[str] = None
    is_primary: Optional[bool] = None
    annotations: List[Dict[str, Any]] = []
    notes: Optional[str] = None


class ValidationMetricsPayload(BaseModel):
    metrics: Dict[str, Any]


# ----------------------------------------------------------------------
# SHARED DEFECT TAXONOMY
# ----------------------------------------------------------------------
@router.get("/taxonomy")
def get_taxonomy():
    settings = get_all_settings()
    return {
        "default_taxonomy": DEFAULT_TAXONOMY,
        "active_classes": get_active_taxonomy(settings),
    }


# ----------------------------------------------------------------------
# PRODUCTS CRUD (MULTI-PRODUCT REGISTRY)
# ----------------------------------------------------------------------
@router.get("/products")
def list_products():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM products ORDER BY updated_at DESC").fetchall()
    conn.close()
    return {"items": [_hydrate_product(dict(r)) for r in rows]}


@router.post("/products")
def create_or_update_product(payload: ProductPayload):
    pid = payload.product_id.strip()
    if not pid:
        raise HTTPException(status_code=400, detail="Product ID is required.")
    now = utc_now_iso()
    conn = get_connection()
    existing = conn.execute("SELECT id FROM products WHERE product_id = ?", (pid,)).fetchone()
    cz_json = json.dumps(payload.critical_zones, ensure_ascii=False)
    dc_json = json.dumps(payload.defect_criteria, ensure_ascii=False)
    cal_json = json.dumps(payload.calibration, ensure_ascii=False)
    am_json = json.dumps(payload.active_models, ensure_ascii=False)
    if existing:
        conn.execute(
            """
            UPDATE products SET
                part_number = ?, product_name = ?, product_category = ?, material = ?, work_order = ?,
                standard_width_mm = ?, standard_height_mm = ?, tolerance_mm = ?,
                pixels_per_mm = ?, defect_only_mode = ?,
                critical_zones_json = ?, defect_criteria_json = ?, calibration_json = ?, active_models_json = ?,
                notes = ?, updated_at = ?
            WHERE product_id = ?
            """,
            (
                payload.part_number.strip(),
                payload.product_name.strip(),
                payload.product_category.strip() or "GENERAL",
                payload.material.strip(),
                payload.work_order.strip(),
                payload.standard_width_mm,
                payload.standard_height_mm,
                payload.tolerance_mm,
                payload.pixels_per_mm,
                1 if payload.defect_only_mode else 0,
                cz_json,
                dc_json,
                cal_json,
                am_json,
                payload.notes.strip(),
                now,
                pid,
            ),
        )
    else:
        conn.execute(
            """
            INSERT INTO products (
                product_id, part_number, product_name, product_category, material, work_order,
                standard_width_mm, standard_height_mm, tolerance_mm,
                pixels_per_mm, defect_only_mode,
                critical_zones_json, defect_criteria_json, calibration_json, active_models_json,
                notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                payload.part_number.strip(),
                payload.product_name.strip(),
                payload.product_category.strip() or "GENERAL",
                payload.material.strip(),
                payload.work_order.strip(),
                payload.standard_width_mm,
                payload.standard_height_mm,
                payload.tolerance_mm,
                payload.pixels_per_mm,
                1 if payload.defect_only_mode else 0,
                cz_json,
                dc_json,
                cal_json,
                am_json,
                payload.notes.strip(),
                now,
                now,
            ),
        )
    conn.commit()
    row = conn.execute("SELECT * FROM products WHERE product_id = ?", (pid,)).fetchone()
    conn.close()
    item = _hydrate_product(dict(row))
    supabase_sync.sync_product(item)
    return item


@router.put("/products/{product_db_id}")
def update_product_by_id(product_db_id: int, payload: ProductPayload):
    now = utc_now_iso()
    conn = get_connection()
    row = conn.execute("SELECT * FROM products WHERE id = ?", (product_db_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Product not found.")
    conn.execute(
        """
        UPDATE products SET
            product_id = ?, part_number = ?, product_name = ?, product_category = ?, material = ?, work_order = ?,
            standard_width_mm = ?, standard_height_mm = ?, tolerance_mm = ?,
            pixels_per_mm = ?, defect_only_mode = ?,
            critical_zones_json = ?, defect_criteria_json = ?, calibration_json = ?, active_models_json = ?,
            notes = ?, updated_at = ?
        WHERE id = ?
        """,
        (
            payload.product_id.strip(),
            payload.part_number.strip(),
            payload.product_name.strip(),
            payload.product_category.strip() or "GENERAL",
            payload.material.strip(),
            payload.work_order.strip(),
            payload.standard_width_mm,
            payload.standard_height_mm,
            payload.tolerance_mm,
            payload.pixels_per_mm,
            1 if payload.defect_only_mode else 0,
            json.dumps(payload.critical_zones, ensure_ascii=False),
            json.dumps(payload.defect_criteria, ensure_ascii=False),
            json.dumps(payload.calibration, ensure_ascii=False),
            json.dumps(payload.active_models, ensure_ascii=False),
            payload.notes.strip(),
            now,
            product_db_id,
        ),
    )
    conn.commit()
    updated = _hydrate_product(dict(conn.execute("SELECT * FROM products WHERE id = ?", (product_db_id,)).fetchone()))
    conn.close()
    supabase_sync.sync_product(updated)
    return updated


@router.delete("/products/{product_db_id}")
def delete_product(product_db_id: int):
    conn = get_connection()
    cur = conn.execute("DELETE FROM products WHERE id = ?", (product_db_id,))
    conn.commit()
    conn.close()
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Product not found.")
    return {"deleted": True, "id": product_db_id}


# ----------------------------------------------------------------------
# SETTINGS & RULES
# ----------------------------------------------------------------------
@router.get("/settings")
def get_settings():
    settings = get_all_settings()
    # Parse defect_classes array nicely for frontend
    try:
        defect_classes = json.loads(settings.get("defect_classes", "[]"))
    except Exception:
        defect_classes = []
    return {
        "settings": settings,
        "defect_classes": defect_classes,
        "rules": get_all_rules(),
        "models": yolo_detector.list_available_weights(),
    }


@router.post("/settings")
def save_settings(payload: SettingsPayload):
    now = utc_now_iso()
    conn = get_connection()
    for key, val in payload.settings.items():
        if isinstance(val, (list, dict)):
            val_str = json.dumps(val, ensure_ascii=False)
        elif isinstance(val, bool):
            val_str = "true" if val else "false"
        else:
            val_str = str(val)
        conn.execute(
            """
            INSERT INTO system_settings (setting_key, setting_value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(setting_key) DO UPDATE SET setting_value = excluded.setting_value, updated_at = excluded.updated_at
            """,
            (key, val_str, now),
        )
    if payload.rules:
        for rkey, rval in payload.rules.items():
            conn.execute(
                """
                UPDATE inspection_rules SET rule_value = ?, updated_at = ? WHERE rule_key = ?
                """,
                (str(rval), now, rkey),
            )
    conn.commit()
    conn.close()
    yolo_detector.invalidate_cache()
    return get_settings()


# ----------------------------------------------------------------------
# SYSTEM STATUS
# ----------------------------------------------------------------------
@router.get("/system/status")
def system_status(check_supabase: bool = False):
    settings = get_all_settings()
    active_model = settings.get("active_model", "best.pt")
    pc_info = patchcore_detector.get_model_info()
    yolo_ready, yolo_msg = yolo_detector.is_model_ready(active_model)
    train_state = training_service.get_status()

    conn = get_connection()
    insp_cnt = conn.execute("SELECT COUNT(*) AS cnt FROM inspection_records").fetchone()["cnt"]
    prod_cnt = conn.execute("SELECT COUNT(*) AS cnt FROM products").fetchone()["cnt"]
    conn.close()

    sb_status = supabase_sync.check_connection() if check_supabase else {
        "configured": bool(settings.get("supabase_url") and settings.get("supabase_publishable_key")),
        "enabled": str(settings.get("supabase_sync_enabled", "true")).lower() == "true",
    }

    return {
        "status": "online",
        "backend": "FastAPI + Ultralytics YOLO + Anomalib PatchCore (wide_resnet50_2) + OpenCV",
        "primary_model": "YOLO (.pt) for defect boxes + PatchCore (wide_resnet50_2 · anomalib) for anomaly screening",
        "anomalib_version": patchcore_detector.anomalib_version,
        "opencv_version": cv2.__version__,
        "model_ready": pc_info["ready"] or yolo_ready,
        "patchcore_ready": pc_info["ready"],
        "patchcore": pc_info,
        "yolo_ready": yolo_ready,
        "yolo_message": yolo_msg,
        "active_model": active_model,
        "inspection_mode": settings.get("inspection_mode", "auto"),
        "yolo_imgsz": int(float(settings.get("yolo_imgsz", "640"))),
        "patchcore_imgsz": int(float(settings.get("patchcore_imgsz", "256"))),
        "use_foreground_isolation": str(settings.get("use_foreground_isolation", "true")).lower() == "true",
        "training": train_state,
        "counts": {
            "inspections": int(insp_cnt),
            "products": int(prod_cnt),
            "training_samples": train_state.get("sample_count", 0),
        },
        "supabase": sb_status,
    }


# ----------------------------------------------------------------------
# 10-IMAGE MODEL TRAINER
# ----------------------------------------------------------------------
@router.get("/training/samples")
def list_training_samples():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM training_samples ORDER BY id DESC").fetchall()
    conn.close()
    items = []
    for r in rows:
        d = dict(r)
        fname = Path(d["image_path"]).name
        try:
            annos = json.loads(d.get("annotations_json") or "[]")
        except Exception:
            annos = []
        items.append({
            "id": d["id"],
            "product_id": d["product_id"],
            "sample_type": d["sample_type"],
            "dataset_status": d.get("dataset_status") or "VERIFIED",
            "camera_angle": d.get("camera_angle") or "Front",
            "is_primary": bool(d.get("is_primary", 0)) or "[PRIMARY]" in str(d.get("notes") or ""),
            "source_inspection_code": d.get("source_inspection_code") or "",
            "roi_bbox": json.loads(d.get("roi_bbox_json") or "[]"),
            "ai_pre_annotations": json.loads(d.get("ai_pre_annotations_json") or "[]"),
            "image_url": f"/training_data/{fname}",
            "image_width": d["image_width"],
            "image_height": d["image_height"],
            "annotations": annos,
            "notes": d["notes"],
            "created_at": d["created_at"],
        })
    return {"total": len(items), "items": items}


@router.post("/training/samples")
async def add_training_sample(
    file: UploadFile = File(...),
    product_id: str = Form(default="GENERAL"),
    sample_type: str = Form(default="NG"),
    annotations_json: str = Form(default="[]"),
    notes: str = Form(default=""),
):
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid training image file.")

    # Normalize size <= 1280px for fast mobile annotation & training
    h, w = img.shape[:2]
    max_dim = max(h, w)
    if max_dim > 1280:
        scale = 1280.0 / float(max_dim)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]

    fname = f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
    dest = TRAINING_DIR / fname
    cv2.imwrite(str(dest), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    try:
        parsed_annos = json.loads(annotations_json)
        if not isinstance(parsed_annos, list):
            parsed_annos = []
    except Exception:
        parsed_annos = []

    now = utc_now_iso()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO training_samples (
            product_id, image_path, image_width, image_height,
            sample_type, annotations_json, notes, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            product_id.strip() or "GENERAL",
            str(dest),
            w,
            h,
            sample_type.strip().upper(),
            json.dumps(parsed_annos, ensure_ascii=False),
            notes.strip(),
            now,
        ),
    )
    sample_id = cur.lastrowid
    conn.commit()
    conn.close()

    return {
        "id": sample_id,
        "product_id": product_id.strip() or "GENERAL",
        "sample_type": sample_type.strip().upper(),
        "image_url": f"/training_data/{fname}",
        "image_width": w,
        "image_height": h,
        "annotations": parsed_annos,
        "notes": notes.strip(),
        "created_at": now,
    }


@router.put("/training/samples/{sample_id}")
def update_training_sample(sample_id: int, payload: AnnotationUpdatePayload):
    conn = get_connection()
    row = conn.execute("SELECT * FROM training_samples WHERE id = ?", (sample_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Training sample not found.")
    new_type = payload.sample_type.upper() if payload.sample_type else row["sample_type"]
    new_pid = payload.product_id.strip() if payload.product_id else row["product_id"]
    new_notes = payload.notes if payload.notes is not None else row["notes"]
    conn.execute(
        """
        UPDATE training_samples
        SET sample_type = ?, product_id = ?, annotations_json = ?, notes = ?
        WHERE id = ?
        """,
        (new_type, new_pid, json.dumps(payload.annotations, ensure_ascii=False), new_notes, sample_id),
    )
    conn.commit()
    conn.close()
    return {"updated": True, "id": sample_id, "annotations": payload.annotations}


@router.post("/training/samples/{sample_id}/verify")
def verify_training_sample(sample_id: int, payload: AnnotationUpdatePayload):
    """Promote a PENDING_REVIEW feedback sample into VERIFIED Ground Truth Dataset after human review."""
    conn = get_connection()
    row = conn.execute("SELECT * FROM training_samples WHERE id = ?", (sample_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Training sample not found.")
    new_type = (payload.sample_type or row["sample_type"] or "OK").strip().upper()
    new_pid = (payload.product_id or row["product_id"] or "GENERAL").strip() or "GENERAL"
    new_notes = (payload.notes if payload.notes is not None else row["notes"]).replace("[PENDING_REVIEW]", "").strip()
    conn.execute(
        """
        UPDATE training_samples
        SET sample_type = ?, product_id = ?, dataset_status = 'VERIFIED',
            annotations_json = ?, notes = ?
        WHERE id = ?
        """,
        (new_type, new_pid, json.dumps(payload.annotations, ensure_ascii=False), new_notes or f"Verified {new_type}", sample_id),
    )
    conn.commit()
    conn.close()
    return {"verified": True, "id": sample_id, "dataset_status": "VERIFIED", "sample_type": new_type, "product_id": new_pid}


@router.delete("/training/samples/{sample_id}")
def delete_training_sample(sample_id: int):
    conn = get_connection()
    row = conn.execute("SELECT image_path FROM training_samples WHERE id = ?", (sample_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Training sample not found.")
    conn.execute("DELETE FROM training_samples WHERE id = ?", (sample_id,))
    conn.commit()
    conn.close()
    try:
        p = Path(row["image_path"])
        if p.exists():
            p.unlink()
    except Exception:
        pass
    return {"deleted": True, "id": sample_id}


@router.post("/training/start")
def start_model_training(payload: TrainingStartPayload):
    settings = get_all_settings()
    min_imgs = int(float(settings.get("min_training_images", "10")))
    return training_service.start_training(
        product_id=payload.product_id,
        epochs=payload.epochs,
        run_yolo=payload.run_yolo,
        min_images=min_imgs,
    )


@router.get("/training/status")
def get_training_status():
    return training_service.get_status()


# ----------------------------------------------------------------------
# WEIGHTS / MODEL VERSION MANAGEMENT & ROLLBACK
# ----------------------------------------------------------------------
@router.get("/models")
def list_models():
    return {"models": yolo_detector.list_available_weights()}


@router.get("/models/versions")
def list_model_versions(product_id: Optional[str] = None, model_type: Optional[str] = None):
    clauses = []
    params: List[Any] = []
    if product_id:
        clauses.append("product_id = ?")
        params.append(product_id.strip())
    if model_type:
        clauses.append("model_type = ?")
        params.append(model_type.strip().lower())
    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    conn = get_connection()
    rows = conn.execute(f"SELECT * FROM model_versions {where_sql} ORDER BY id DESC", params).fetchall()
    conn.close()
    items = []
    for r in rows:
        d = dict(r)
        d["is_active"] = bool(d.get("is_active", 0))
        d["training_params"] = json.loads(d.get("training_params_json") or "{}")
        d["validation_metrics"] = json.loads(d.get("validation_metrics_json") or "{}")
        items.append(d)
    return {"items": items}


@router.post("/models/versions/{model_id}/approve")
def approve_model_version(model_id: str):
    """Explicitly approve & activate a CANDIDATE model version (never auto-overwrites production)."""
    conn = get_connection()
    target = conn.execute("SELECT * FROM model_versions WHERE model_id = ?", (model_id,)).fetchone()
    if not target:
        conn.close()
        raise HTTPException(status_code=404, detail="Model version not found.")
    t = dict(target)
    conn.execute(
        "UPDATE model_versions SET is_active = 0, approval_status = CASE WHEN is_active = 1 THEN 'ARCHIVED' ELSE approval_status END WHERE product_id = ? AND model_type = ?",
        (t["product_id"], t["model_type"]),
    )
    conn.execute(
        "UPDATE model_versions SET is_active = 1, approval_status = 'APPROVED' WHERE model_id = ?",
        (model_id,),
    )
    conn.commit()
    conn.close()
    patchcore_detector.invalidate_cache()
    yolo_detector.invalidate_cache()
    return {"approved": True, "model_id": model_id, "product_id": t["product_id"], "version": t["version"]}


@router.post("/models/versions/{model_id}/rollback")
def rollback_model_version(model_id: str):
    """Rollback active production model to a previously archived version."""
    return approve_model_version(model_id)


@router.post("/models/versions/{model_id}/metrics")
def save_model_validation_metrics(model_id: str, payload: ValidationMetricsPayload):
    conn = get_connection()
    target = conn.execute("SELECT id FROM model_versions WHERE model_id = ?", (model_id,)).fetchone()
    if not target:
        conn.close()
        raise HTTPException(status_code=404, detail="Model version not found.")
    metrics_obj = {**payload.metrics, "validated_at": utc_now_iso()}
    conn.execute(
        "UPDATE model_versions SET validation_metrics_json = ? WHERE model_id = ?",
        (json.dumps(metrics_obj, ensure_ascii=False), model_id),
    )
    conn.commit()
    conn.close()
    return {"saved": True, "model_id": model_id, "validation_metrics": metrics_obj}


@router.post("/models/upload")
async def upload_yolo_weights(file: UploadFile = File(...)):
    name = Path(file.filename or "best.pt").name
    if not name.lower().endswith(".pt"):
        raise HTTPException(status_code=400, detail="Only Ultralytics YOLO .pt model files are supported.")
    raw = await file.read()
    if len(raw) < 1024:
        raise HTTPException(status_code=400, detail="Uploaded .pt model file appears invalid or empty.")
    dest = WEIGHTS_DIR / name
    dest.write_bytes(raw)
    yolo_detector.invalidate_cache()
    return {"uploaded": True, "name": name, "size_mb": round(len(raw) / (1024 * 1024), 2)}
