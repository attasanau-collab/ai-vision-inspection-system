"""
Inspection & Dashboard API Routes:
- POST /api/inspection/upload
- POST /api/inspection/run
- GET  /api/inspection/result/{id}
- GET  /api/inspection/result/{id}/pdf
- DELETE /api/inspection/result/{id}
- GET  /api/inspection/history
- GET  /api/dashboard/stats
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.database import (
    RESULTS_DIR,
    TRAINING_DIR,
    UPLOADS_DIR,
    get_all_rules,
    get_all_settings,
    get_connection,
    utc_now_iso,
)
from backend.services import (
    ai_vision_judge,
    decision_engine,
    draw_inspection_annotations,
    draw_verdict_frame,
    generate_inspection_pdf,
    measurement_service,
    opencv_processor,
    patchcore_detector,
    render_foreground_debug,
    strip_letterbox_borders,
    supabase_sync,
    yolo_detector,
)

router = APIRouter(prefix="/api", tags=["inspection"])


class DecisionOverrideRequest(BaseModel):
    decision: str
    reason: Optional[str] = None


def _save_upload_file(upload: UploadFile, target_dir: Path, prefix: str = "img") -> Path:
    suffix = Path(upload.filename or "capture.jpg").suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        suffix = ".jpg"
    fname = f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{suffix}"
    dest = target_dir / fname
    raw = upload.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    # Validate & normalize via OpenCV so corrupt files are rejected immediately
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image file.")
    # Downscale ultra-large mobile camera photos (>1600px) to keep processing snappy on phone & CPU
    h, w = img.shape[:2]
    max_dim = max(h, w)
    if max_dim > 1600:
        scale = 1600.0 / float(max_dim)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dest), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return dest


def _fetch_product_standard(product_id: str) -> Optional[Dict[str, Any]]:
    if not product_id.strip():
        return None
    conn = get_connection()
    row = conn.execute("SELECT * FROM products WHERE product_id = ?", (product_id.strip(),)).fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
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


def _fetch_active_patchcore_artifact(product_id: str) -> Optional[str]:
    pid = (product_id or "GENERAL").strip() or "GENERAL"
    conn = get_connection()
    row = conn.execute(
        "SELECT artifact_path FROM model_versions WHERE product_id = ? AND model_type = 'patchcore' AND is_active = 1 AND approval_status = 'APPROVED' ORDER BY id DESC LIMIT 1",
        (pid,),
    ).fetchone()
    if not row and pid != "GENERAL":
        row = conn.execute(
            "SELECT artifact_path FROM model_versions WHERE product_id = 'GENERAL' AND model_type = 'patchcore' AND is_active = 1 AND approval_status = 'APPROVED' ORDER BY id DESC LIMIT 1"
        ).fetchone()
    conn.close()
    if row and row["artifact_path"] and Path(row["artifact_path"]).exists():
        return str(row["artifact_path"])
    return None


def _fetch_reference_samples(product_id: str) -> tuple[List[str], List[str]]:
    """Return matching VERIFIED Reference OK and Reference NG local file paths for this Product ID."""
    pid = product_id.strip() or "GENERAL"
    conn = get_connection()
    rows = conn.execute(
        "SELECT image_path, sample_type, is_primary FROM training_samples WHERE product_id = ? AND COALESCE(dataset_status, 'VERIFIED') = 'VERIFIED' ORDER BY is_primary DESC, id DESC",
        (pid,),
    ).fetchall()
    if not rows:
        rows = conn.execute(
            "SELECT image_path, sample_type, is_primary FROM training_samples WHERE COALESCE(dataset_status, 'VERIFIED') = 'VERIFIED' ORDER BY is_primary DESC, id DESC"
        ).fetchall()
    conn.close()
    ok_paths = [r["image_path"] for r in rows if str(r["sample_type"]).upper() == "OK" and Path(r["image_path"]).exists()]
    ng_paths = [r["image_path"] for r in rows if str(r["sample_type"]).upper() != "OK" and Path(r["image_path"]).exists()]
    return ok_paths[:3], ng_paths[:2]


def _hydrate_inspection(record_row: Dict[str, Any]) -> Dict[str, Any]:
    conn = get_connection()
    insp_id = record_row["id"]
    det_rows = conn.execute(
        "SELECT * FROM detection_results WHERE inspection_id = ? ORDER BY confidence DESC",
        (insp_id,),
    ).fetchall()
    meas_row = conn.execute(
        "SELECT * FROM measurement_results WHERE inspection_id = ?",
        (insp_id,),
    ).fetchone()
    ver_rows = conn.execute(
        "SELECT * FROM verification_results WHERE inspection_id = ? ORDER BY step_number ASC",
        (insp_id,),
    ).fetchall()
    conn.close()

    orig_name = Path(record_row["original_image_path"]).name if record_row.get("original_image_path") else ""
    ann_name = Path(record_row["annotated_image_path"]).name if record_row.get("annotated_image_path") else ""
    multi_names = []
    try:
        for p in json.loads(record_row.get("multi_angle_paths") or "[]"):
            multi_names.append(f"/uploads/{Path(p).name}")
    except Exception:
        pass

    detections = []
    class_counts: Dict[str, int] = {}
    for d in det_rows:
        dd = dict(d)
        xyxy = [dd["bbox_x1"], dd["bbox_y1"], dd["bbox_x2"], dd["bbox_y2"]]
        det_item = {
            "id": dd["id"],
            "label": dd["class_name"],
            "class_name": dd["class_name"],
            "status_tag": dd["status_tag"],
            "confidence": dd["confidence"],
            "xyxy": xyxy,
            "bbox": xyxy,
            "area_px": dd["area_px"],
            "source": dd["source"],
        }
        detections.append(det_item)
        if dd["status_tag"] != "OK":
            class_counts[dd["class_name"]] = class_counts.get(dd["class_name"], 0) + 1

    try:
        opencv_analysis = json.loads(record_row.get("opencv_summary") or "{}")
    except Exception:
        opencv_analysis = {}

    measurement = dict(meas_row) if meas_row else {}
    if measurement:
        measurement["calibrated"] = bool(measurement.get("calibrated"))
        measurement["defect_only_mode"] = bool(measurement.get("defect_only_mode"))
        if measurement.get("within_tolerance") is not None:
            measurement["within_tolerance"] = bool(measurement["within_tolerance"])

    heatmap_url = ""
    mask_url = ""
    fg_debug_url = ""
    contract_score = None
    contract_threshold = None
    contract_error = None
    if isinstance(opencv_analysis, dict):
        heatmap_url = str(opencv_analysis.get("heatmap_image_url", ""))
        mask_url = str(opencv_analysis.get("mask_image_url", ""))
        fg_debug_url = str(opencv_analysis.get("foreground_debug_url", ""))
        contract_score = opencv_analysis.get("contract_score")
        contract_threshold = opencv_analysis.get("contract_threshold")
        contract_error = opencv_analysis.get("contract_error")

    return {
        "id": insp_id,
        "inspection_code": record_row["inspection_code"],
        "product_id": record_row["product_id"],
        "part_number": record_row["part_number"],
        "product_name": record_row["product_name"],
        "material": record_row["material"],
        "work_order": record_row["work_order"],
        "original_image_path": record_row["original_image_path"],
        "annotated_image_path": record_row["annotated_image_path"],
        "original_image_url": f"/uploads/{orig_name}" if orig_name else "",
        "annotated_image_url": f"/results/{ann_name}" if ann_name else "",
        "heatmap_url": heatmap_url,
        "heatmap_image_url": heatmap_url,
        "mask_url": mask_url,
        "foreground_debug_url": fg_debug_url,
        "multi_angle_urls": multi_names,
        "decision": record_row["decision"],
        "decision_reason": record_row["decision_reason"],
        "model_used": record_row["model_used"],
        "model_ready": bool(record_row["model_ready"]),
        "score": contract_score,
        "threshold": contract_threshold,
        "baseline": opencv_analysis.get("patchcore_baseline") if isinstance(opencv_analysis, dict) else None,
        "shape_completeness": opencv_analysis.get("shape_completeness") if isinstance(opencv_analysis, dict) else None,
        "ai_vision_judge": opencv_analysis.get("ai_vision_judge") if isinstance(opencv_analysis, dict) else None,
        "ai_vision_proposals": (opencv_analysis.get("ai_vision_judge") or {}).get("defects", []) if isinstance(opencv_analysis, dict) else [],
        "advisory": opencv_analysis.get("advisory") if isinstance(opencv_analysis, dict) else None,
        "model_assessments": opencv_analysis.get("model_assessments") if isinstance(opencv_analysis, dict) else None,
        "evidence_fusion": opencv_analysis.get("evidence_fusion") if isinstance(opencv_analysis, dict) else None,
        "camera_angle": record_row.get("camera_angle") or (opencv_analysis.get("camera_angle") if isinstance(opencv_analysis, dict) else "Front") or "Front",
        "reasons": opencv_analysis.get("reasons") if isinstance(opencv_analysis, dict) else [],
        "recommendations": opencv_analysis.get("recommendations") if isinstance(opencv_analysis, dict) else [],
        "reference_ok_urls": opencv_analysis.get("reference_ok_urls") if isinstance(opencv_analysis, dict) else [],
        "reference_ng_urls": opencv_analysis.get("reference_ng_urls") if isinstance(opencv_analysis, dict) else [],
        "runtime_mode": "Full Python Backend Mode",
        "boxes": detections,
        "error": contract_error,
        "defect_count": record_row["defect_count"],
        "ok_region_count": record_row["ok_region_count"],
        "avg_confidence": record_row["avg_confidence"],
        "class_counts": class_counts,
        "detections": detections,
        "opencv_analysis": opencv_analysis,
        "measurement": measurement,
        "verifications": [dict(v) for v in ver_rows],
        "processing_time_ms": record_row["processing_time_ms"],
        "defect_only_mode": bool(record_row["defect_only_mode"]),
        "synced_supabase": bool(record_row["synced_supabase"]),
        "created_at": record_row["created_at"],
    }


@router.post("/inspection/upload")
async def upload_inspection_image(
    file: UploadFile = File(...),
):
    """Step 1: Upload raw mobile camera / gallery photo and return preview metadata."""
    saved = _save_upload_file(file, UPLOADS_DIR, prefix="cap")
    img = cv2.imread(str(saved))
    h, w = img.shape[:2]
    return {
        "uploaded": True,
        "filename": saved.name,
        "image_path": str(saved),
        "image_url": f"/uploads/{saved.name}",
        "width": w,
        "height": h,
    }


@router.post("/inspection/run")
async def run_inspection(
    file: Optional[UploadFile] = File(default=None),
    extra_files: Optional[List[UploadFile]] = File(default=None),
    uploaded_filename: Optional[str] = Form(default=None),
    product_id: str = Form(default=""),
    part_number: str = Form(default=""),
    product_name: str = Form(default=""),
    material: str = Form(default=""),
    work_order: str = Form(default=""),
    camera_angle: str = Form(default="Front"),
    defect_only_mode: Optional[str] = Form(default=None),
    inspection_mode: Optional[str] = Form(default=None),
    use_foreground_isolation: Optional[str] = Form(default=None),
):
    """
    Strict 5-Step Quality Inspection Pipeline:
      - Strips dark letterbox/pillarbox borders before model preprocessing
      - Role separation:
          * YOLO (.pt): Labeled defect bounding boxes `boxes: [{ label, confidence, xyxy }]` ONLY
          * PatchCore (Anomalib wide_resnet50_2): Anomaly screening (`score`, `threshold`, `heatmap_url`, `mask_url`) ONLY — NO fake boxes
      - Produces foreground isolation debug preview (`foreground_debug_url`)
      - Returns strict contract: model_used, decision (OK|NG|REVIEW|NOT_VERIFIED), score, threshold, boxes, heatmap_url
    """
    t0 = time.perf_counter()

    # STEP 1: Acquire & preprocess image (strip dark letterbox/pillarbox bars)
    if file is not None:
        orig_path = _save_upload_file(file, UPLOADS_DIR, prefix="insp")
    elif uploaded_filename:
        candidate = UPLOADS_DIR / Path(uploaded_filename).name
        if not candidate.exists():
            raise HTTPException(status_code=404, detail="Previously uploaded image not found.")
        orig_path = candidate
    else:
        raise HTTPException(status_code=400, detail="Please capture or select an image before running inspection.")

    extra_paths: List[str] = []
    if extra_files:
        for ef in extra_files:
            if ef and ef.filename:
                p = _save_upload_file(ef, UPLOADS_DIR, prefix="angle")
                extra_paths.append(str(p))

    raw_bgr = cv2.imread(str(orig_path))
    if raw_bgr is None:
        raise HTTPException(status_code=400, detail="Failed to decode image for processing.")

    image_bgr, letterbox_info = strip_letterbox_borders(raw_bgr)
    if letterbox_info.get("stripped"):
        cv2.imwrite(str(orig_path), image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    settings = get_all_settings()
    rules = get_all_rules()

    # STEP 2: Product Identification
    product_standard = _fetch_product_standard(product_id)
    resolved_part_number = part_number.strip() or (product_standard["part_number"] if product_standard else "")
    resolved_product_name = product_name.strip() or (product_standard["product_name"] if product_standard else "")
    resolved_material = material.strip() or (product_standard["material"] if product_standard else "")
    resolved_work_order = work_order.strip() or (product_standard["work_order"] if product_standard else "")

    if defect_only_mode is not None:
        use_defect_only = defect_only_mode.strip().lower() in ("true", "1", "yes", "on")
    elif product_standard is not None:
        use_defect_only = bool(product_standard.get("defect_only_mode", 1))
    else:
        use_defect_only = str(settings.get("default_defect_only_mode", "true")).lower() == "true"

    if use_foreground_isolation is not None:
        fg_iso_enabled = use_foreground_isolation.strip().lower() in ("true", "1", "yes", "on")
    else:
        fg_iso_enabled = str(settings.get("use_foreground_isolation", "true")).lower() == "true"

    selected_mode = (inspection_mode or settings.get("inspection_mode", "auto")).strip().lower()
    if selected_mode not in ("auto", "yolo", "patchcore", "both"):
        selected_mode = "auto"

    product_info = {
        "product_id": product_id.strip(),
        "part_number": resolved_part_number,
        "product_name": resolved_product_name,
        "material": resolved_material,
        "work_order": resolved_work_order,
    }

    # STEP 3A: OpenCV Image Analysis (always real)
    canny_low = int(float(settings.get("opencv_canny_low", "60")))
    canny_high = int(float(settings.get("opencv_canny_high", "160")))
    min_area = int(float(settings.get("opencv_min_area", "120")))
    sensitivity = float(settings.get("opencv_anomaly_sensitivity", "0.55"))
    yolo_imgsz = int(float(settings.get("yolo_imgsz", "640")))

    opencv_result = opencv_processor.analyze(
        image_bgr,
        canny_low=canny_low,
        canny_high=canny_high,
        min_area=min_area,
    )
    opencv_result["letterbox"] = letterbox_info

    # STEP 3B: Strict Role-Separated Model Execution
    #  - YOLO (.pt) -> real labeled boxes ONLY (`boxes: [{label, confidence, xyxy}]`)
    #  - PatchCore (Anomalib wide_resnet50_2) -> anomaly screening (`score`, `threshold`, `heatmap_url`, `mask_url`) ONLY
    active_model = settings.get("active_model", "best.pt")
    conf_thresh = float(settings.get("confidence_threshold", "0.35"))
    iou_thresh = float(settings.get("iou_threshold", "0.45"))

    run_yolo = selected_mode in ("auto", "yolo", "both")
    run_patchcore = selected_mode in ("auto", "patchcore", "both")

    yolo_res = (
        yolo_detector.detect(
            image_bgr,
            active_model_name=active_model,
            conf_threshold=conf_thresh,
            iou_threshold=iou_thresh,
            imgsz=yolo_imgsz,
        )
        if run_yolo
        else {"model_ready": False, "model_name": "", "status_message": "YOLO not selected", "error": None, "boxes": [], "defect_count": 0, "ok_count": 0, "avg_confidence": 0.0, "max_confidence": 0.0}
    )

    prod_cal = (product_standard or {}).get("calibration") or {}
    pc_thresh_mult = float(prod_cal.get("patchcore_threshold") or settings.get("patchcore_threshold", "1.25"))
    active_pc_artifact = _fetch_active_patchcore_artifact(product_info["product_id"])
    pc_res = (
        patchcore_detector.predict(
            image_bgr,
            sensitivity=float(prod_cal.get("sensitivity") or sensitivity),
            use_foreground_isolation=fg_iso_enabled,
            threshold_multiplier=pc_thresh_mult,
            product_id=product_info["product_id"] or "GENERAL",
            artifact_path=active_pc_artifact,
        )
        if run_patchcore
        else {
            "model_ready": False,
            "model_name": "",
            "status_message": "PatchCore not selected",
            "error": None,
            "is_anomalous": None,
            "anomaly_score": None,
            "image_threshold": None,
            "pixel_threshold": None,
            "baseline": None,
            "shape_completeness": None,
            "anomaly_zones": [],
            "foreground_bbox": [0, 0, image_bgr.shape[1] - 1, image_bgr.shape[0] - 1],
            "foreground_isolated": False,
            "foreground_debug_bgr": render_foreground_debug(image_bgr, [0, 0, image_bgr.shape[1] - 1, image_bgr.shape[0] - 1], False, used_isolation=False),
            "heatmap_bgr": None,
            "mask_bgr": None,
        }
    )

    opencv_result["foreground_isolation"] = {
        "used": fg_iso_enabled,
        "found": bool(pc_res.get("foreground_isolated", False)),
        "suspect_clip": bool(pc_res.get("suspect_clip", False)),
        "bbox": pc_res.get("foreground_bbox", []),
    }

    # Assemble strict model readiness & contract metrics
    yolo_ready = bool(yolo_res["model_ready"])
    pc_ready = bool(pc_res["model_ready"])
    inference_error = yolo_res.get("error") or pc_res.get("error")

    # If user explicitly picked a single mode (e.g. "yolo" or "patchcore"), that chosen model MUST be ready
    if selected_mode == "yolo":
        model_ready = yolo_ready and inference_error is None
        unready_reason = yolo_res["status_message"] if not model_ready else ""
    elif selected_mode == "patchcore":
        model_ready = pc_ready and inference_error is None
        unready_reason = pc_res["status_message"] if not model_ready else ""
    elif selected_mode == "both":
        model_ready = yolo_ready and pc_ready and inference_error is None
        unready_reason = " | ".join(m for ok, m in ((yolo_ready, yolo_res["status_message"]), (pc_ready, pc_res["status_message"])) if not ok)
    else:
        # auto: ready if at least one real model (YOLO .pt or PatchCore) succeeded without error
        model_ready = (yolo_ready or pc_ready) and inference_error is None
        unready_reason = (
            "ยังไม่มีโมเดลที่พร้อมใช้งาน (ไม่พบ YOLO best.pt และยังไม่ได้เทรน PatchCore wide_resnet50_2)"
            if not model_ready
            else ""
        )

    # Boxes strictly come from YOLO ONLY — NEVER fabricated from PatchCore heatmap!
    real_boxes: List[Dict[str, Any]] = list(yolo_res.get("boxes", [])) if yolo_ready else []
    defect_boxes = [d for d in real_boxes if d.get("status_tag") != "OK"]
    ok_boxes = [d for d in real_boxes if d.get("status_tag") == "OK"]

    model_used_parts: List[str] = []
    if yolo_ready:
        model_used_parts.append(f"YOLO ({yolo_res['model_name']})")
    if pc_ready:
        model_used_parts.append(pc_res["model_name"])
        opencv_result["patchcore"] = {
            "backbone": patchcore_detector.backbone,
            "anomalib_version": patchcore_detector.anomalib_version,
            "anomaly_score": pc_res["anomaly_score"],
            "image_threshold": pc_res["image_threshold"],
            "pixel_threshold": pc_res["pixel_threshold"],
            "anomaly_area_ratio": pc_res.get("anomaly_area_ratio", 0.0),
            "is_anomalous": pc_res["is_anomalous"],
            "foreground_bbox": pc_res["foreground_bbox"],
        }
        if pc_res.get("baseline"):
            opencv_result["patchcore_baseline"] = pc_res["baseline"]
        if pc_res.get("shape_completeness"):
            opencv_result["shape_completeness"] = pc_res["shape_completeness"]

    # Contract score & threshold reflect the actual screening/detection model that ran
    if pc_ready:
        contract_score = pc_res["anomaly_score"]
        contract_threshold = pc_res["image_threshold"]
    elif yolo_ready:
        contract_score = yolo_res.get("max_confidence", 0.0)
        contract_threshold = conf_thresh
    else:
        contract_score = None
        contract_threshold = None

    opencv_result["contract_score"] = contract_score
    opencv_result["contract_threshold"] = contract_threshold
    opencv_result["contract_error"] = inference_error

    # STEP 3C: AI Vision Judge (Model B — Structured JSON with Original + Preprocessed Crop + Reference OK/NG)
    ref_ok_paths, ref_ng_paths = _fetch_reference_samples(product_info["product_id"])
    ref_ok_urls = [f"/training_data/{Path(p).name}" for p in ref_ok_paths]
    ref_ng_urls = [f"/training_data/{Path(p).name}" for p in ref_ng_paths]

    fg_bbox = pc_res.get("foreground_bbox") or [0, 0, image_bgr.shape[1] - 1, image_bgr.shape[0] - 1]
    fx1, fy1, fx2, fy2 = [int(v) for v in fg_bbox]
    prep_crop = image_bgr[max(0, fy1):max(1, fy2), max(0, fx1):max(1, fx2)]
    try:
        defect_criteria = json.loads(settings.get("defect_classes", "[]"))
    except Exception:
        defect_criteria = []

    ai_judge_res = ai_vision_judge.judge(
        original_bgr=image_bgr,
        preprocessed_bgr=prep_crop if prep_crop.size > 0 else None,
        reference_ok_paths=ref_ok_paths,
        reference_ng_paths=ref_ng_paths,
        product_info=product_info,
        product_standard=product_standard,
        defect_criteria=(product_standard or {}).get("defect_criteria") or defect_criteria,
        camera_angle=camera_angle.strip() or "Front",
        cv_context={
            "sharpness": opencv_result.get("quality", {}).get("sharpness_score"),
            "brightness": opencv_result.get("quality", {}).get("brightness_mean"),
            "score": contract_score,
            "threshold": contract_threshold,
        },
    )
    if ai_judge_res.get("available"):
        model_used_parts.append(f"AI Vision Judge ({ai_judge_res.get('provider')})")

    ai_result = {
        "model_ready": model_ready,
        "unready_reason": unready_reason,
        "error": inference_error,
        "yolo_ready": yolo_ready,
        "yolo_error": yolo_res.get("error"),
        "patchcore_ready": pc_ready,
        "patchcore_error": pc_res.get("error"),
        "patchcore_anomalous": pc_res.get("is_anomalous") if pc_ready else None,
        "patchcore_borderline": bool(pc_res.get("is_borderline", False)) if pc_ready else False,
        "patchcore_hard_ng": bool(pc_res.get("is_hard_ng", False)) if pc_ready else False,
        "patchcore_has_peak": bool(pc_res.get("has_localized_peak", False)) if pc_ready else False,
        "hard_ng_threshold": pc_res.get("hard_ng_threshold") if pc_ready else None,
        "baseline": pc_res.get("baseline") if pc_ready else None,
        "score": contract_score,
        "threshold": contract_threshold,
        "model_used": " + ".join(model_used_parts) if model_used_parts else "None (Not Ready)",
        "boxes": real_boxes,
        "detections": real_boxes,
        "defect_count": len(defect_boxes),
        "ok_region_count": len(ok_boxes),
        "avg_confidence": yolo_res.get("avg_confidence", 0.0) if yolo_ready else (float(contract_score) if contract_score is not None else 0.0),
    }

    # STEP 4: Metrology
    measurement_result = measurement_service.measure(
        opencv_analysis=opencv_result,
        product_standard=product_standard,
        defect_only_mode=use_defect_only,
        default_pixels_per_mm=float(settings.get("default_pixels_per_mm", "0")),
        default_tolerance_mm=float(settings.get("default_tolerance_mm", "2.0")),
    )

    # STEP 5: Unified Decision Engine + 10-Point Verification
    decision, decision_reason, verifications, verdict_extra = decision_engine.evaluate(
        product_info=product_info,
        product_standard=product_standard,
        ai_result=ai_result,
        opencv_result=opencv_result,
        measurement_result=measurement_result,
        rules=rules,
        settings=settings,
        ai_judge=ai_judge_res,
        shape_analysis=pc_res.get("shape_completeness"),
    )

    opencv_result["ai_vision_judge"] = ai_judge_res
    opencv_result["model_assessments"] = verdict_extra["model_assessments"]
    opencv_result["evidence_fusion"] = verdict_extra["evidence_fusion"]
    opencv_result["reasons"] = verdict_extra["reasons"]
    opencv_result["recommendations"] = verdict_extra["recommendations"]
    opencv_result["reference_ok_urls"] = ref_ok_urls
    opencv_result["reference_ng_urls"] = ref_ng_urls
    opencv_result["camera_angle"] = camera_angle.strip() or "Front"
    if ai_judge_res.get("advisory_summary_th"):
        opencv_result["advisory"] = {
            "advisory_summary_th": ai_judge_res["advisory_summary_th"],
            "provider": ai_judge_res.get("provider", ""),
            "model": ai_judge_res.get("model", ""),
            "is_decision_maker": False,
        }

    # Render real YOLO boxes when present; otherwise if PatchCore ran, render a clean OK / NOK verdict frame
    # around the foreground object (keeping JSON `boxes: []` strictly free of fabricated defect classes)
    if real_boxes:
        annotated_bgr = draw_inspection_annotations(
            image_bgr=image_bgr,
            detections=real_boxes,
            opencv_contours=None,
            decision=decision,
        )
    elif pc_ready and decision in ("OK", "NG"):
        annotated_bgr = draw_verdict_frame(
            image_bgr=image_bgr,
            fg_bbox=pc_res.get("foreground_bbox"),
            decision=decision,
            score=contract_score,
            threshold=contract_threshold,
            anomaly_zones=pc_res.get("anomaly_zones"),
            completeness=pc_res.get("shape_completeness"),
        )
    else:
        annotated_bgr = image_bgr.copy()
    insp_code = f"INS-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
    annotated_path = RESULTS_DIR / f"{insp_code}_annotated.jpg"
    cv2.imwrite(str(annotated_path), annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # Save PatchCore Heatmap & Mask if PatchCore ran
    if pc_res.get("heatmap_bgr") is not None:
        heatmap_path = RESULTS_DIR / f"{insp_code}_heatmap.jpg"
        cv2.imwrite(str(heatmap_path), pc_res["heatmap_bgr"], [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        opencv_result["heatmap_image_url"] = f"/results/{heatmap_path.name}"
    if pc_res.get("mask_bgr") is not None:
        mask_path = RESULTS_DIR / f"{insp_code}_mask.jpg"
        cv2.imwrite(str(mask_path), pc_res["mask_bgr"], [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        opencv_result["mask_image_url"] = f"/results/{mask_path.name}"

    # Always save Foreground Isolation Debug image for operator inspection!
    if pc_res.get("foreground_debug_bgr") is not None:
        fg_path = RESULTS_DIR / f"{insp_code}_fg_debug.jpg"
        cv2.imwrite(str(fg_path), pc_res["foreground_debug_bgr"], [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        opencv_result["foreground_debug_url"] = f"/results/{fg_path.name}"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    created_at = utc_now_iso()

    # Persist to SQLite
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO inspection_records (
            inspection_code, product_id, part_number, product_name, material, work_order, camera_angle,
            original_image_path, annotated_image_path, multi_angle_paths,
            decision, decision_reason, model_used, model_ready,
            defect_count, ok_region_count, avg_confidence,
            opencv_summary, processing_time_ms, defect_only_mode, synced_supabase, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
        """,
        (
            insp_code,
            product_info["product_id"],
            product_info["part_number"],
            product_info["product_name"],
            product_info["material"],
            product_info["work_order"],
            camera_angle.strip() or "Front",
            str(orig_path),
            str(annotated_path),
            json.dumps(extra_paths),
            decision,
            decision_reason,
            ai_result["model_used"],
            1 if model_ready else 0,
            len(defect_boxes),
            len(ok_boxes),
            ai_result["avg_confidence"],
            json.dumps(opencv_result, ensure_ascii=False),
            elapsed_ms,
            1 if use_defect_only else 0,
            created_at,
        ),
    )
    inspection_id = cur.lastrowid

    for d in real_boxes:
        x1, y1, x2, y2 = d["xyxy"]
        cur.execute(
            """
            INSERT INTO detection_results (
                inspection_id, class_name, status_tag, confidence,
                bbox_x1, bbox_y1, bbox_x2, bbox_y2, area_px, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                inspection_id,
                d["class_name"],
                d["status_tag"],
                d["confidence"],
                x1,
                y1,
                x2,
                y2,
                d.get("area_px", 0.0),
                d.get("source", "yolo"),
            ),
        )

    cur.execute(
        """
        INSERT INTO measurement_results (
            inspection_id, calibrated, defect_only_mode, pixels_per_mm,
            width_px, height_px, area_px, width_mm, height_mm, area_mm2,
            standard_width_mm, standard_height_mm, tolerance_mm,
            width_deviation_mm, height_deviation_mm, shape_type,
            circularity, aspect_ratio, within_tolerance, summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            inspection_id,
            1 if measurement_result["calibrated"] else 0,
            1 if measurement_result["defect_only_mode"] else 0,
            measurement_result["pixels_per_mm"],
            measurement_result["width_px"],
            measurement_result["height_px"],
            measurement_result["area_px"],
            measurement_result["width_mm"],
            measurement_result["height_mm"],
            measurement_result["area_mm2"],
            measurement_result["standard_width_mm"],
            measurement_result["standard_height_mm"],
            measurement_result["tolerance_mm"],
            measurement_result["width_deviation_mm"],
            measurement_result["height_deviation_mm"],
            measurement_result["shape_type"],
            measurement_result["circularity"],
            measurement_result["aspect_ratio"],
            None if measurement_result["within_tolerance"] is None else (1 if measurement_result["within_tolerance"] else 0),
            measurement_result["summary"],
        ),
    )

    for v in verifications:
        cur.execute(
            """
            INSERT INTO verification_results (
                inspection_id, step_number, rule_key, rule_name, rule_name_th, status, detail
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                inspection_id,
                v["step_number"],
                v["rule_key"],
                v["rule_name"],
                v["rule_name_th"],
                v["status"],
                v["detail"],
            ),
        )

    conn.commit()
    row = conn.execute("SELECT * FROM inspection_records WHERE id = ?", (inspection_id,)).fetchone()
    conn.close()

    hydrated = _hydrate_inspection(dict(row))

    # Best-effort cloud sync to Supabase
    synced = supabase_sync.sync_inspection(hydrated)
    if synced:
        conn2 = get_connection()
        conn2.execute("UPDATE inspection_records SET synced_supabase = 1 WHERE id = ?", (inspection_id,))
        conn2.commit()
        conn2.close()
        hydrated["synced_supabase"] = True

    return hydrated


@router.get("/inspection/result/{inspection_id}")
def get_inspection_result(inspection_id: str):
    conn = get_connection()
    if inspection_id.isdigit():
        row = conn.execute("SELECT * FROM inspection_records WHERE id = ?", (int(inspection_id),)).fetchone()
    else:
        row = conn.execute("SELECT * FROM inspection_records WHERE inspection_code = ?", (inspection_id,)).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="Inspection record not found.")
    return _hydrate_inspection(dict(row))


@router.patch("/inspection/result/{inspection_id}/decision")
def override_inspection_decision(inspection_id: str, body: DecisionOverrideRequest):
    """Allow on-site operator to confirm or toggle OK / NG decision and sync immediately to Supabase."""
    new_decision = body.decision.strip().upper()
    if new_decision not in ("OK", "NG", "REVIEW"):
        raise HTTPException(status_code=400, detail="Decision must be OK, NG, or REVIEW.")

    conn = get_connection()
    if inspection_id.isdigit():
        row = conn.execute("SELECT * FROM inspection_records WHERE id = ?", (int(inspection_id),)).fetchone()
    else:
        row = conn.execute("SELECT * FROM inspection_records WHERE inspection_code = ?", (inspection_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Inspection record not found.")

    rec = dict(row)
    insp_id = rec["id"]
    try:
        cv_summary = json.loads(rec.get("opencv_summary") or "{}")
    except Exception:
        cv_summary = {}

    score_val = cv_summary.get("contract_score")
    thresh_val = cv_summary.get("contract_threshold")
    score_txt = f" · Score {float(score_val):.3f}" if score_val is not None else ""
    reason = (body.reason or "").strip() or (
        f"ผู้ตรวจสอบหน้างานยืนยันผ่านมาตรฐาน (OK){score_txt}"
        if new_decision == "OK"
        else f"ผู้ตรวจสอบหน้างานยืนยันพบตำหนิ / ไม่ผ่านมาตรฐาน (NG){score_txt}"
        if new_decision == "NG"
        else "ผู้ตรวจสอบกำหนดให้รอตรวจสอบซ้ำ (REVIEW)"
    )

    cv_summary["operator_override"] = {
        "previous_decision": rec.get("decision", "REVIEW"),
        "confirmed_decision": new_decision,
        "updated_at": utc_now_iso(),
    }

    # Redraw annotated OK / NOK frame if no YOLO boxes exist so saved image matches confirmed status
    det_cnt = conn.execute("SELECT COUNT(*) AS cnt FROM detection_results WHERE inspection_id = ?", (insp_id,)).fetchone()["cnt"]
    orig_path = Path(rec.get("original_image_path") or "")
    ann_path = Path(rec.get("annotated_image_path") or "")
    if det_cnt == 0 and orig_path.exists() and ann_path.parent.exists():
        img = cv2.imread(str(orig_path))
        if img is not None:
            fg_bbox = (cv_summary.get("foreground_isolation") or {}).get("bbox")
            redrawn = draw_verdict_frame(
                image_bgr=img,
                fg_bbox=fg_bbox,
                decision=new_decision,
                score=float(score_val) if score_val is not None else None,
                threshold=float(thresh_val) if thresh_val is not None else None,
            )
            cv2.imwrite(str(ann_path), redrawn, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    new_defect_count = 0 if new_decision == "OK" else max(1, int(rec.get("defect_count") or 0))
    new_ok_count = max(1, int(rec.get("ok_region_count") or 0)) if new_decision == "OK" else 0

    conn.execute(
        """
        UPDATE inspection_records
        SET decision = ?, decision_reason = ?, defect_count = ?, ok_region_count = ?,
            opencv_summary = ?, synced_supabase = 0
        WHERE id = ?
        """,
        (
            new_decision,
            reason,
            new_defect_count,
            new_ok_count,
            json.dumps(cv_summary, ensure_ascii=False),
            insp_id,
        ),
    )
    conn.commit()
    updated_row = conn.execute("SELECT * FROM inspection_records WHERE id = ?", (insp_id,)).fetchone()
    conn.close()

    hydrated = _hydrate_inspection(dict(updated_row))
    synced = supabase_sync.sync_inspection(hydrated)
    if synced:
        conn2 = get_connection()
        conn2.execute("UPDATE inspection_records SET synced_supabase = 1 WHERE id = ?", (insp_id,))
        conn2.commit()
        conn2.close()
        hydrated["synced_supabase"] = True
    return hydrated


@router.post("/inspection/result/{inspection_id}/send-to-training")
def send_inspection_to_training(inspection_id: str):
    """Training Feedback Loop: Send an inspection into Training Center as PENDING_REVIEW (strictly separated from Ground Truth)."""
    rec = get_inspection_result(inspection_id)
    orig_src = Path(rec.get("original_image_path") or "")
    if not orig_src.exists():
        raise HTTPException(status_code=404, detail="Original inspection image not found on disk.")

    dest_name = f"fb_{rec['inspection_code']}_{uuid.uuid4().hex[:5]}.jpg"
    dest_path = TRAINING_DIR / dest_name
    shutil.copy2(str(orig_src), str(dest_path))

    img = cv2.imread(str(dest_path))
    ih, iw = img.shape[:2] if img is not None else (0, 0)

    # Pre-populate AI Vision Proposals as pre-annotations (NEVER auto-verified!)
    ai_proposals = []
    for d in (rec.get("ai_vision_proposals") or []):
        pb = d.get("proposed_bbox")
        if pb and len(pb) == 4:
            ai_proposals.append({
                "status_tag": "NOK",
                "class_name": d.get("type", "OTHER_DEFECT"),
                "bbox": pb,
                "source": "ai_vision_proposal",
                "severity": d.get("severity", "MEDIUM"),
                "description": d.get("description", ""),
            })

    fg_bbox = (rec.get("opencv_analysis") or {}).get("foreground_isolation", {}).get("bbox", [])
    suggested_type = "OK" if rec.get("decision") == "OK" else "NG"
    now = utc_now_iso()

    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO training_samples (
            product_id, image_path, image_width, image_height, sample_type,
            dataset_status, camera_angle, roi_bbox_json, ai_pre_annotations_json,
            source_inspection_code, is_primary, annotations_json, notes, created_at
        ) VALUES (?, ?, ?, ?, ?, 'PENDING_REVIEW', ?, ?, ?, ?, 0, ?, ?, ?)
        """,
        (
            rec.get("product_id") or "GENERAL",
            str(dest_path),
            iw,
            ih,
            suggested_type,
            rec.get("camera_angle") or "Front",
            json.dumps(fg_bbox),
            json.dumps(ai_proposals, ensure_ascii=False),
            rec.get("inspection_code") or "",
            json.dumps(ai_proposals, ensure_ascii=False),
            f"[PENDING_REVIEW] From {rec.get('inspection_code')} ({rec.get('decision')})",
            now,
        ),
    )
    sample_id = cur.lastrowid
    conn.commit()
    conn.close()
    return {
        "submitted": True,
        "sample_id": sample_id,
        "dataset_status": "PENDING_REVIEW",
        "product_id": rec.get("product_id") or "GENERAL",
        "ai_pre_annotations_count": len(ai_proposals),
    }


@router.get("/inspection/result/{inspection_id}/pdf")
def export_inspection_pdf(inspection_id: str):
    record = get_inspection_result(inspection_id)
    pdf_path = RESULTS_DIR / f"{record['inspection_code']}_report.pdf"
    generate_inspection_pdf(record, pdf_path)
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"{record['inspection_code']}_QC_Report.pdf",
    )


@router.delete("/inspection/result/{inspection_id}")
def delete_inspection_result(inspection_id: int):
    conn = get_connection()
    row = conn.execute("SELECT * FROM inspection_records WHERE id = ?", (inspection_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Inspection record not found.")
    conn.execute("DELETE FROM inspection_records WHERE id = ?", (inspection_id,))
    conn.commit()
    conn.close()
    return {"deleted": True, "id": inspection_id}


@router.get("/inspection/history")
def get_inspection_history(
    decision: Optional[str] = Query(default=None),
    product_id: Optional[str] = Query(default=None),
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    clauses = []
    params: List[Any] = []

    if decision and decision.upper() in ("OK", "NG", "REVIEW", "NOT_VERIFIED"):
        clauses.append("decision = ?")
        params.append(decision.upper())
    if product_id:
        clauses.append("product_id LIKE ?")
        params.append(f"%{product_id.strip()}%")
    if date_from:
        clauses.append("substr(created_at, 1, 10) >= ?")
        params.append(date_from.strip()[:10])
    if date_to:
        clauses.append("substr(created_at, 1, 10) <= ?")
        params.append(date_to.strip()[:10])
    if search:
        q = f"%{search.strip()}%"
        clauses.append("(inspection_code LIKE ? OR product_id LIKE ? OR product_name LIKE ? OR part_number LIKE ?)")
        params.extend([q, q, q, q])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    conn = get_connection()
    total = conn.execute(f"SELECT COUNT(*) AS cnt FROM inspection_records {where_sql}", params).fetchone()["cnt"]
    rows = conn.execute(
        f"SELECT * FROM inspection_records {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
        [*params, limit, offset],
    ).fetchall()

    items = []
    for r in rows:
        d = dict(r)
        dets = conn.execute(
            "SELECT class_name, status_tag, confidence FROM detection_results WHERE inspection_id = ?",
            (d["id"],),
        ).fetchall()
        defect_types = sorted({x["class_name"] for x in dets if x["status_tag"] != "OK"})
        orig_name = Path(d["original_image_path"]).name if d.get("original_image_path") else ""
        ann_name = Path(d["annotated_image_path"]).name if d.get("annotated_image_path") else ""
        items.append({
            "id": d["id"],
            "inspection_code": d["inspection_code"],
            "product_id": d["product_id"],
            "part_number": d["part_number"],
            "product_name": d["product_name"],
            "work_order": d["work_order"],
            "decision": d["decision"],
            "decision_reason": d["decision_reason"],
            "defect_count": d["defect_count"],
            "ok_region_count": d["ok_region_count"],
            "defect_types": defect_types,
            "avg_confidence": d["avg_confidence"],
            "original_image_url": f"/uploads/{orig_name}" if orig_name else "",
            "annotated_image_url": f"/results/{ann_name}" if ann_name else "",
            "synced_supabase": bool(d["synced_supabase"]),
            "created_at": d["created_at"],
        })
    conn.close()

    return {"total": int(total), "items": items}


@router.get("/dashboard/stats")
def get_dashboard_stats():
    conn = get_connection()
    totals = conn.execute(
        """
        SELECT
            COUNT(*) AS total,
            SUM(CASE WHEN decision = 'OK' THEN 1 ELSE 0 END) AS ok_count,
            SUM(CASE WHEN decision = 'NG' THEN 1 ELSE 0 END) AS ng_count,
            SUM(CASE WHEN decision = 'REVIEW' THEN 1 ELSE 0 END) AS review_count
        FROM inspection_records
        """
    ).fetchone()

    daily_rows = conn.execute(
        """
        SELECT
            substr(created_at, 1, 10) AS day,
            SUM(CASE WHEN decision = 'OK' THEN 1 ELSE 0 END) AS ok_count,
            SUM(CASE WHEN decision = 'NG' THEN 1 ELSE 0 END) AS ng_count,
            SUM(CASE WHEN decision = 'REVIEW' THEN 1 ELSE 0 END) AS review_count
        FROM inspection_records
        GROUP BY substr(created_at, 1, 10)
        ORDER BY day DESC
        LIMIT 7
        """
    ).fetchall()

    defect_dist_rows = conn.execute(
        """
        SELECT class_name, COUNT(*) AS cnt
        FROM detection_results
        WHERE status_tag != 'OK'
        GROUP BY class_name
        ORDER BY cnt DESC
        LIMIT 8
        """
    ).fetchall()

    recent_rows = conn.execute(
        "SELECT * FROM inspection_records ORDER BY id DESC LIMIT 6"
    ).fetchall()
    conn.close()

    total = int(totals["total"] or 0)
    ok_count = int(totals["ok_count"] or 0)
    ng_count = int(totals["ng_count"] or 0)
    review_count = int(totals["review_count"] or 0)
    pass_rate = round((ok_count / float(total)) * 100.0, 2) if total > 0 else 0.0

    recent = []
    for r in recent_rows:
        d = dict(r)
        ann_name = Path(d["annotated_image_path"]).name if d.get("annotated_image_path") else ""
        recent.append({
            "id": d["id"],
            "inspection_code": d["inspection_code"],
            "product_id": d["product_id"] or "Unassigned",
            "product_name": d["product_name"] or "-",
            "decision": d["decision"],
            "defect_count": d["defect_count"],
            "avg_confidence": d["avg_confidence"],
            "annotated_image_url": f"/results/{ann_name}" if ann_name else "",
            "created_at": d["created_at"],
        })

    return {
        "total": total,
        "ok_count": ok_count,
        "ng_count": ng_count,
        "review_count": review_count,
        "pass_rate": pass_rate,
        "daily_trend": [dict(r) for r in reversed(daily_rows)],
        "defect_distribution": [dict(r) for r in defect_dist_rows],
        "recent_inspections": recent,
    }


def _box_iou(a: List[float], b: List[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ab - inter)
