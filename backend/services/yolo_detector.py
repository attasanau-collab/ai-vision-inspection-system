"""
Primary Defect Bounding-Box Detector: Ultralytics YOLO (.pt).
- Emits ONLY real model detections: { label, confidence, xyxy, status_tag, class_name, bbox, area_px, source }
- NEVER fabricates, mocks, or hardcodes bounding boxes when weights are missing or inference fails
- Respects configured imgsz and reports explicit inference errors for strict 10-Point Verification
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.database import WEIGHTS_DIR
from .defect_taxonomy import normalize_defect_code

logger = logging.getLogger(__name__)

OK_CLASS_NAMES = {"ok", "pass", "good", "normal", "conforming", "ok_zone", "ok_part"}


class YOLODetector:
    def __init__(self) -> None:
        self._model = None
        self._loaded_model_path: Optional[Path] = None
        self._ultralytics_available = self._check_ultralytics()

    @staticmethod
    def _check_ultralytics() -> bool:
        try:
            import ultralytics  # noqa: F401
            return True
        except Exception:
            return False

    def list_available_weights(self) -> List[Dict[str, Any]]:
        weights = []
        if WEIGHTS_DIR.exists():
            for f in sorted(WEIGHTS_DIR.glob("*.pt")):
                if f.name.startswith("patchcore_"):
                    continue
                stat = f.stat()
                weights.append({
                    "name": f.name,
                    "path": str(f),
                    "size_mb": round(stat.st_size / (1024 * 1024), 2),
                    "is_custom": f.name == "best.pt" or not f.name.startswith(("yolov8", "yolo11")),
                })
        return weights

    def resolve_model_path(self, active_model_name: str = "best.pt") -> Optional[Path]:
        if active_model_name and not active_model_name.startswith("patchcore_"):
            candidate = WEIGHTS_DIR / active_model_name
            if candidate.exists() and candidate.is_file() and candidate.stat().st_size > 1024:
                return candidate
        fallback = WEIGHTS_DIR / "best.pt"
        if fallback.exists() and fallback.is_file() and fallback.stat().st_size > 1024:
            return fallback
        return None

    def is_model_ready(self, active_model_name: str = "best.pt") -> Tuple[bool, str]:
        if not self._ultralytics_available:
            return False, "Ultralytics YOLO library is not installed."
        model_path = self.resolve_model_path(active_model_name)
        if model_path is None:
            return (
                False,
                f"ไม่พบไฟล์โมเดล YOLO '{active_model_name}' ในโฟลเดอร์ weights/ — ไม่สามารถวาดกรอบชื่อตำหนิได้จนกว่าจะเทรนหรืออัปโหลดไฟล์ .pt",
            )
        return True, f"YOLO model ready: {model_path.name}"

    def _load_model(self, model_path: Path):
        if self._model is not None and self._loaded_model_path == model_path:
            return self._model
        from ultralytics import YOLO

        logger.info("Loading YOLO weights from %s", model_path)
        self._model = YOLO(str(model_path))
        self._loaded_model_path = model_path
        return self._model

    def invalidate_cache(self) -> None:
        self._model = None
        self._loaded_model_path = None

    def detect(
        self,
        image_bgr: np.ndarray,
        active_model_name: str = "best.pt",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
    ) -> Dict[str, Any]:
        """Run real Ultralytics YOLO inference on BGR image and return real boxes only."""
        ready, message = self.is_model_ready(active_model_name)
        if not ready:
            return {
                "model_ready": False,
                "model_name": "",
                "status_message": message,
                "error": None,
                "imgsz": imgsz,
                "threshold": conf_threshold,
                "boxes": [],
                "detections": [],
                "defect_count": 0,
                "ok_count": 0,
                "avg_confidence": 0.0,
                "max_confidence": 0.0,
                "class_counts": {},
            }

        model_path = self.resolve_model_path(active_model_name)
        assert model_path is not None

        try:
            model = self._load_model(model_path)
            results = model.predict(
                source=image_bgr,
                conf=conf_threshold,
                iou=iou_threshold,
                imgsz=int(imgsz),
                verbose=False,
            )
        except Exception as exc:
            logger.exception("YOLO inference failed")
            return {
                "model_ready": False,
                "model_name": model_path.name,
                "status_message": f"YOLO inference failed: {exc}",
                "error": {"code": "YOLO_INFERENCE_ERROR", "message": str(exc)},
                "imgsz": imgsz,
                "threshold": conf_threshold,
                "boxes": [],
                "detections": [],
                "defect_count": 0,
                "ok_count": 0,
                "avg_confidence": 0.0,
                "max_confidence": 0.0,
                "class_counts": {},
            }

        boxes: List[Dict[str, Any]] = []
        class_counts: Dict[str, int] = {}
        conf_sum = 0.0
        max_conf = 0.0
        defect_count = 0
        ok_count = 0

        if results and len(results) > 0:
            res = results[0]
            names = res.names if hasattr(res, "names") else {}
            if res.boxes is not None and len(res.boxes) > 0:
                boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)

                for (x1, y1, x2, y2), conf, cls_id in zip(boxes_xyxy, confs, clss):
                    raw_name = str(names.get(int(cls_id), f"Class_{cls_id}")).strip()
                    is_ok = raw_name.lower().replace(" ", "_") in OK_CLASS_NAMES or raw_name.lower().startswith("ok")
                    canonical_name = "OK" if is_ok else normalize_defect_code(raw_name, allow_custom=True)
                    status_tag = "OK" if is_ok else "NOK"
                    xyxy = [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)]
                    area_px = max(0.0, float((x2 - x1) * (y2 - y1)))
                    c_val = round(float(conf), 4)

                    det = {
                        "label": canonical_name,
                        "class_name": canonical_name,
                        "raw_label": raw_name,
                        "status_tag": status_tag,
                        "confidence": c_val,
                        "xyxy": xyxy,
                        "bbox": xyxy,
                        "area_px": round(area_px, 1),
                        "source": "yolo_detection",
                    }
                    boxes.append(det)
                    conf_sum += c_val
                    if c_val > max_conf:
                        max_conf = c_val
                    if is_ok:
                        ok_count += 1
                    else:
                        defect_count += 1
                        class_counts[raw_name] = class_counts.get(raw_name, 0) + 1

        avg_conf = round(conf_sum / len(boxes), 4) if boxes else 0.0

        return {
            "model_ready": True,
            "model_name": model_path.name,
            "status_message": "YOLO inference completed successfully.",
            "error": None,
            "imgsz": imgsz,
            "threshold": conf_threshold,
            "boxes": boxes,
            "detections": boxes,
            "defect_count": defect_count,
            "ok_count": ok_count,
            "avg_confidence": avg_conf,
            "max_confidence": max_conf,
            "class_counts": class_counts,
        }


def draw_verdict_frame(
    image_bgr: np.ndarray,
    fg_bbox: Optional[List[int]],
    decision: str = "REVIEW",
    score: Optional[float] = None,
    threshold: Optional[float] = None,
    anomaly_zones: Optional[List[Dict[str, Any]]] = None,
    completeness: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Draw clean OK / NOK framing:
      - OK: crisp Green frame around product with raw distance vs threshold
      - NG: localized Red box(es) ONLY around the actual anomalous region(s) (or incomplete-shape indicator),
            NEVER a lazy full-ROI red rectangle when localized regions exist!
    """
    annotated = image_bgr.copy()
    h, w = annotated.shape[:2]
    if fg_bbox and len(fg_bbox) == 4:
        x1, y1, x2, y2 = [int(v) for v in fg_bbox]
    else:
        x1, y1 = int(round(w * 0.08)), int(round(h * 0.08))
        x2, y2 = int(round(w * 0.92)), int(round(h * 0.92))
    x1, y1 = max(2, min(w - 10, x1)), max(2, min(h - 10, y1))
    x2, y2 = max(x1 + 8, min(w - 2, x2)), max(y1 + 8, min(h - 2, y2))

    scale = max(0.55, min(1.2, w / 900.0))
    thickness = max(2, int(round(3 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.52, 0.60 * scale)

    def _draw_box(box: List[int], color: Tuple[int, int, int], label: str) -> None:
        bx1, by1, bx2, by2 = [int(v) for v in box]
        bx1, by1 = max(2, min(w - 6, bx1)), max(2, min(h - 6, by1))
        bx2, by2 = max(bx1 + 6, min(w - 2, bx2)), max(by1 + 6, min(h - 2, by2))
        cv2.rectangle(annotated, (bx1, by1), (bx2, by2), color, thickness)
        if label:
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, 2)
            ly = max(th + 12, by1)
            cv2.rectangle(annotated, (bx1, ly - th - 10), (min(w - 2, bx1 + tw + 16), ly), color, -1)
            cv2.putText(annotated, label, (bx1 + 8, ly - 5), font, font_scale, (255, 255, 255), 2, cv2.LINE_AA)

    d = str(decision or "REVIEW").upper()
    if d == "OK":
        lbl = f"OK · d={score:.2f} / th={threshold:.2f}" if (score is not None and threshold is not None) else (f"OK · d={score:.2f}" if score is not None else "OK")
        _draw_box([x1, y1, x2, y2], (74, 163, 22), lbl)
    elif d == "NG":
        shape_failed = bool(completeness and completeness.get("status") == "FAIL")
        # Draw subtle product boundary reference
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (38, 38, 220) if shape_failed else (139, 116, 100), max(1, thickness - 1))
        if shape_failed:
            lbl = f"NOK · Incomplete (AR {completeness.get('test_ar', 0):.2f} vs {completeness.get('ok_ar_mean', 0):.2f})"
            _draw_box([x1, y1, x2, y2], (38, 38, 220), lbl)
        if anomaly_zones:
            for z in anomaly_zones[:3]:
                zb = z.get("bbox")
                zs = z.get("score")
                if zb and len(zb) == 4:
                    _draw_box(zb, (38, 38, 220), f"NOK · d={float(zs):.2f}" if zs is not None else "NOK")
        elif not shape_failed:
            lbl = f"NOK · d={score:.2f}" if score is not None else "NOK"
            _draw_box([x1, y1, x2, y2], (38, 38, 220), lbl)
    else:
        _draw_box([x1, y1, x2, y2], (6, 119, 217), d)
    return annotated


def draw_inspection_annotations(
    image_bgr: np.ndarray,
    detections: List[Dict[str, Any]],
    opencv_contours: Optional[List[Dict[str, Any]]] = None,
    decision: str = "REVIEW",
) -> np.ndarray:
    """
    Draw ONLY real YOLO bounding boxes on the image (Green for OK classes, Red for NOK defect classes).
    If detections is empty (e.g. PatchCore-only anomaly screening), returns the clean original image
    without fabricating any boxes.
    """
    annotated = image_bgr.copy()
    if not detections:
        return annotated

    h, w = annotated.shape[:2]
    scale = max(0.55, min(1.3, w / 900.0))
    box_thickness = max(2, int(round(3 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, 0.62 * scale)
    text_thickness = max(1, int(round(1.8 * scale)))

    for det in detections:
        coords = det.get("xyxy") or det.get("bbox")
        if not coords or len(coords) != 4:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in coords]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        is_ok = det.get("status_tag", "NOK") == "OK"
        color = (56, 163, 22) if is_ok else (38, 38, 220)
        conf_pct = int(round(float(det.get("confidence", 0.0)) * 100))
        cls_name = det.get("label") or det.get("class_name") or "Defect"

        if is_ok:
            label = f"OK {conf_pct}%" if cls_name.lower() in OK_CLASS_NAMES else f"OK · {cls_name} {conf_pct}%"
        else:
            label = f"NOK · {cls_name} {conf_pct}%"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, box_thickness)
        _draw_label_pill(annotated, label, x1, y1, color, font, font_scale, text_thickness)

    return annotated


def _draw_label_pill(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: Tuple[int, int, int],
    font: int,
    font_scale: float,
    thickness: int,
) -> None:
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x = 8
    pad_y = 6
    box_h = th + pad_y * 2
    box_w = tw + pad_x * 2

    top = y - box_h if y - box_h >= 0 else y
    left = max(0, min(x, img.shape[1] - box_w))

    cv2.rectangle(img, (left, top), (left + box_w, top + box_h), bg_color, -1)
    cv2.putText(
        img,
        text,
        (left + pad_x, top + th + pad_y - 1),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


yolo_detector = YOLODetector()
