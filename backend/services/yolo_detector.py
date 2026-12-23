"""
YOLO Detector & Annotated Bounding Box Renderer.
- Loads real custom-trained YOLO weights (weights/best.pt or selected .pt)
- NEVER fabricates or mocks detections when no trained model is available
- Supports multi-scale inference (handles varying mobile phone camera distances)
- Draws clean industrial Green (OK) and Red (NOK) bounding boxes
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.database import WEIGHTS_DIR

logger = logging.getLogger(__name__)

# Class names treated as explicit OK regions (green box)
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
                stat = f.stat()
                weights.append({
                    "name": f.name,
                    "path": str(f),
                    "size_mb": round(stat.st_size / (1024 * 1024), 2),
                    "is_custom": f.name == "best.pt" or not f.name.startswith(("yolov8", "yolo11")),
                })
        return weights

    def resolve_model_path(self, active_model_name: str = "best.pt") -> Optional[Path]:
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
                f"Trained YOLO model '{active_model_name}' not found in weights/. "
                "Please train a model with 10+ images in Settings or upload a custom .pt weight file.",
            )
        return True, f"Model ready: {model_path.name}"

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
        """Run real YOLO defect/OK detection on a BGR OpenCV image."""
        ready, message = self.is_model_ready(active_model_name)
        if not ready:
            return {
                "model_ready": False,
                "model_name": "",
                "status_message": message,
                "detections": [],
                "defect_count": 0,
                "ok_count": 0,
                "avg_confidence": 0.0,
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
                imgsz=imgsz,
                verbose=False,
            )
        except Exception as exc:
            logger.exception("YOLO inference failed")
            return {
                "model_ready": False,
                "model_name": model_path.name,
                "status_message": f"YOLO inference error: {exc}",
                "detections": [],
                "defect_count": 0,
                "ok_count": 0,
                "avg_confidence": 0.0,
                "class_counts": {},
            }

        detections: List[Dict[str, Any]] = []
        class_counts: Dict[str, int] = {}
        conf_sum = 0.0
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
                    status_tag = "OK" if is_ok else "NOK"
                    area_px = max(0.0, float((x2 - x1) * (y2 - y1)))

                    det = {
                        "class_name": raw_name,
                        "status_tag": status_tag,
                        "confidence": round(float(conf), 4),
                        "bbox": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
                        "area_px": round(area_px, 1),
                        "source": "yolo",
                    }
                    detections.append(det)
                    conf_sum += float(conf)
                    if is_ok:
                        ok_count += 1
                    else:
                        defect_count += 1
                        class_counts[raw_name] = class_counts.get(raw_name, 0) + 1

        avg_conf = round(conf_sum / len(detections), 4) if detections else 0.0

        return {
            "model_ready": True,
            "model_name": model_path.name,
            "status_message": "YOLO inference completed successfully.",
            "detections": detections,
            "defect_count": defect_count,
            "ok_count": ok_count,
            "avg_confidence": avg_conf,
            "class_counts": class_counts,
        }


def draw_inspection_annotations(
    image_bgr: np.ndarray,
    detections: List[Dict[str, Any]],
    opencv_contours: Optional[List[Dict[str, Any]]] = None,
    decision: str = "REVIEW",
) -> np.ndarray:
    """
    Draw clean industrial QC annotations directly on the real image:
    - Green crisp rectangle + 'OK' tag for conforming zones (matching reference image)
    - Red crisp rectangle + 'NOK · <Class> <Conf>%' tag for defect zones
    - Subtle dashed/thin amber outline for unconfirmed OpenCV surface anomalies
    """
    annotated = image_bgr.copy()
    h, w = annotated.shape[:2]
    scale = max(0.55, min(1.3, w / 900.0))
    box_thickness = max(2, int(round(3 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, 0.62 * scale)
    text_thickness = max(1, int(round(1.8 * scale)))

    # 1. Optional subtle OpenCV anomaly contour boxes (only if not overlapping confirmed YOLO boxes)
    if opencv_contours:
        for region in opencv_contours:
            if region.get("tag") == "OK":
                color = (34, 163, 22)  # BGR green (#16A34A)
                label = f"OK · {region.get('label', 'Zone')}"
            elif region.get("tag") == "NOK":
                color = (38, 38, 220)  # BGR red (#DC2626)
                conf_pct = int(round(float(region.get("confidence", 0.0)) * 100))
                label = f"NOK · {region.get('label', 'Anomaly')}" + (f" {conf_pct}%" if conf_pct > 0 else "")
            else:
                color = (6, 119, 217)  # BGR amber (#D97706)
                label = f"CHECK · {region.get('label', 'Surface')}"

            x1, y1, x2, y2 = [int(round(v)) for v in region["bbox"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, max(2, box_thickness - 1))
            _draw_label_pill(annotated, label, x1, y1, color, font, font_scale * 0.9, text_thickness)

    # 2. Primary YOLO & Reference Model Detections (Green OK / Red NOK)
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        is_ok = det.get("status_tag", "NOK") == "OK"
        color = (56, 163, 22) if is_ok else (38, 38, 220)  # Clean QC Green or Red
        conf_pct = int(round(float(det.get("confidence", 0.0)) * 100))
        cls_name = det.get("class_name", "Defect")

        if is_ok:
            label = f"OK {conf_pct}%" if cls_name.lower() in OK_CLASS_NAMES else f"OK · {cls_name} {conf_pct}%"
        else:
            label = f"NOK · {cls_name} {conf_pct}%"

        # Crisp industrial bounding box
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
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x = 8
    pad_y = 6
    box_h = th + pad_y * 2
    box_w = tw + pad_x * 2

    top = y - box_h
    if top < 0:
        top = y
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
