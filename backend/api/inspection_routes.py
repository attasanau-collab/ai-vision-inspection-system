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
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from backend.database import (
    RESULTS_DIR,
    UPLOADS_DIR,
    get_all_rules,
    get_all_settings,
    get_connection,
    utc_now_iso,
)
from backend.services import (
    decision_engine,
    draw_inspection_annotations,
    generate_inspection_pdf,
    measurement_service,
    opencv_processor,
    patchcore_detector,
    supabase_sync,
    yolo_detector,
)

router = APIRouter(prefix="/api", tags=["inspection"])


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
    return dict(row) if row else None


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
        det_item = {
            "id": dd["id"],
            "class_name": dd["class_name"],
            "status_tag": dd["status_tag"],
            "confidence": dd["confidence"],
            "bbox": [dd["bbox_x1"], dd["bbox_y1"], dd["bbox_x2"], dd["bbox_y2"]],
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
    if isinstance(opencv_analysis, dict):
        heatmap_url = str(opencv_analysis.get("heatmap_image_url", ""))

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
        "heatmap_image_url": heatmap_url,
        "multi_angle_urls": multi_names,
        "decision": record_row["decision"],
        "decision_reason": record_row["decision_reason"],
        "model_used": record_row["model_used"],
        "model_ready": bool(record_row["model_ready"]),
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
    defect_only_mode: Optional[str] = Form(default=None),
):
    """
    Full 5-Step AI Quality Inspection Pipeline:
      STEP 1: Camera Image Acquisition
      STEP 2: Product Identification
      STEP 3: AI Vision (YOLO + Scale-Invariant Reference + OpenCV)
      STEP 4: Metrology (Calibrated mm or Defect-Only Mode)
      STEP 5: Decision Engine + 10-Point Verification -> OK / NG / REVIEW
    """
    t0 = time.perf_counter()

    # STEP 1: Acquire image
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

    image_bgr = cv2.imread(str(orig_path))
    if image_bgr is None:
        raise HTTPException(status_code=400, detail="Failed to decode image for OpenCV/YOLO processing.")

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

    product_info = {
        "product_id": product_id.strip(),
        "part_number": resolved_part_number,
        "product_name": resolved_product_name,
        "material": resolved_material,
        "work_order": resolved_work_order,
    }

    # STEP 3A: OpenCV Structural & Surface Analysis (always real)
    canny_low = int(float(settings.get("opencv_canny_low", "60")))
    canny_high = int(float(settings.get("opencv_canny_high", "160")))
    min_area = int(float(settings.get("opencv_min_area", "120")))
    sensitivity = float(settings.get("opencv_anomaly_sensitivity", "0.55"))

    opencv_result = opencv_processor.analyze(
        image_bgr,
        canny_low=canny_low,
        canny_high=canny_high,
        min_area=min_area,
    )

    # STEP 3B: PRIMARY MODEL — PatchCore (wide_resnet50_2 on Anomalib) + Optional YOLO
    active_model = settings.get("active_model", "best.pt")
    conf_thresh = float(settings.get("confidence_threshold", "0.35"))
    iou_thresh = float(settings.get("iou_threshold", "0.45"))

    pc_res = patchcore_detector.predict(
        image_bgr,
        sensitivity=sensitivity,
    )

    yolo_res = yolo_detector.detect(
        image_bgr,
        active_model_name=active_model,
        conf_threshold=conf_thresh,
        iou_threshold=iou_thresh,
    )

    combined_detections: List[Dict[str, Any]] = []
    model_ready = False
    model_used_parts: List[str] = []

    if pc_res["model_ready"]:
        model_ready = True
        model_used_parts.append(pc_res["model_name"])
        combined_detections.extend(pc_res["detections"])
        opencv_result["patchcore"] = {
            "backbone": patchcore_detector.backbone,
            "anomalib_version": patchcore_detector.anomalib_version,
            "anomaly_score": pc_res["anomaly_score"],
            "image_threshold": pc_res["image_threshold"],
            "pixel_threshold": pc_res["pixel_threshold"],
            "foreground_bbox": pc_res["foreground_bbox"],
        }

    if yolo_res["model_ready"]:
        model_ready = True
        model_used_parts.append(f"YOLO ({yolo_res['model_name']})")
        for yd in yolo_res["detections"]:
            dup = any(
                _box_iou(yd["bbox"], cd["bbox"]) > 0.45 and yd["status_tag"] == cd["status_tag"]
                for cd in combined_detections
            )
            if not dup:
                combined_detections.append(yd)

    defect_dets = [d for d in combined_detections if d.get("status_tag") != "OK"]
    ok_dets = [d for d in combined_detections if d.get("status_tag") == "OK"]
    avg_conf = (
        round(sum(float(d["confidence"]) for d in combined_detections) / len(combined_detections), 4)
        if combined_detections
        else 0.0
    )

    ai_result = {
        "model_ready": model_ready,
        "model_used": " + ".join(model_used_parts) if model_used_parts else "Not Trained / Not Ready",
        "patchcore_status": pc_res["status_message"],
        "yolo_status": yolo_res["status_message"],
        "detections": combined_detections,
        "defect_count": len(defect_dets),
        "ok_region_count": len(ok_dets),
        "avg_confidence": avg_conf,
    }

    # STEP 4: Metrology
    measurement_result = measurement_service.measure(
        opencv_analysis=opencv_result,
        product_standard=product_standard,
        defect_only_mode=use_defect_only,
        default_pixels_per_mm=float(settings.get("default_pixels_per_mm", "0")),
        default_tolerance_mm=float(settings.get("default_tolerance_mm", "2.0")),
    )

    # STEP 5: Decision Engine + 10-Point Verification
    decision, decision_reason, verifications = decision_engine.evaluate(
        product_info=product_info,
        product_standard=product_standard,
        ai_result=ai_result,
        opencv_result=opencv_result,
        measurement_result=measurement_result,
        rules=rules,
        settings=settings,
    )

    # Render real annotated image (Green OK boxes & Red NOK boxes on real image) + PatchCore Heatmap
    annotated_bgr = draw_inspection_annotations(
        image_bgr=image_bgr,
        detections=combined_detections,
        opencv_contours=None,
        decision=decision,
    )
    insp_code = f"INS-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
    annotated_path = RESULTS_DIR / f"{insp_code}_annotated.jpg"
    cv2.imwrite(str(annotated_path), annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    if pc_res.get("heatmap_bgr") is not None:
        heatmap_path = RESULTS_DIR / f"{insp_code}_heatmap.jpg"
        cv2.imwrite(str(heatmap_path), pc_res["heatmap_bgr"], [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        opencv_result["heatmap_image_url"] = f"/results/{heatmap_path.name}"

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    created_at = utc_now_iso()

    # Persist to SQLite
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO inspection_records (
            inspection_code, product_id, part_number, product_name, material, work_order,
            original_image_path, annotated_image_path, multi_angle_paths,
            decision, decision_reason, model_used, model_ready,
            defect_count, ok_region_count, avg_confidence,
            opencv_summary, processing_time_ms, defect_only_mode, synced_supabase, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
        """,
        (
            insp_code,
            product_info["product_id"],
            product_info["part_number"],
            product_info["product_name"],
            product_info["material"],
            product_info["work_order"],
            str(orig_path),
            str(annotated_path),
            json.dumps(extra_paths),
            decision,
            decision_reason,
            ai_result["model_used"],
            1 if model_ready else 0,
            len(defect_dets),
            len(ok_dets),
            avg_conf,
            json.dumps(opencv_result, ensure_ascii=False),
            elapsed_ms,
            1 if use_defect_only else 0,
            created_at,
        ),
    )
    inspection_id = cur.lastrowid

    for d in combined_detections:
        x1, y1, x2, y2 = d["bbox"]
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

    if decision and decision.upper() in ("OK", "NG", "REVIEW"):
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
