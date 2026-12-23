"""
Primary Industrial Visual Anomaly Detector:
  PatchCore (wide_resnet50_2 backbone on Anomalib)

Features:
  - Uses official anomalib.models.image.patchcore.torch_model.PatchcoreModel
    with backbone="wide_resnet50_2", layers=("layer2", "layer3"), K-Center Greedy Coreset subsampling
  - Scale-Invariant Foreground Object Isolation: crops ONLY the main foreground object in front of
    the mobile camera (rejecting floor tiles, grout lines, tables, and shadows) before PatchCore inference
  - Zero manual bounding-box drawing required: trains directly from normal (OK) product photos
    (and optionally auto-calibrates thresholds with NG photos if provided)
  - Produces pixel-level Anomaly Heatmap + crisp Green (OK) and Red (NOK) bounding boxes
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from backend.database import WEIGHTS_DIR, utc_now_iso

logger = logging.getLogger(__name__)

# Suppress noisy upstream deprecation warnings from timm/anomalib internals
warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", category=FutureWarning, module="anomalib")

PATCHCORE_CKPT_PATH = WEIGHTS_DIR / "patchcore_wide_resnet50_2.pt"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def isolate_foreground_object(image_bgr: np.ndarray) -> Tuple[List[int], bool]:
    """
    Isolate the single main foreground object in front of the camera so:
      1) Varying mobile phone distances (near/far) normalize to the same object scale
      2) Background surfaces (floor tiles, grout seams, tables) are NEVER inspected as defects
    Returns ([x1, y1, x2, y2], found_bool).
    """
    h, w = image_bgr.shape[:2]
    max_side = 360.0
    scale = min(1.0, max_side / float(max(h, w)))
    sw, sh = max(48, int(w * scale)), max(48, int(h * scale))
    small = cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    # Robust background estimation using MEDIAN of 4 border strips (immune to floor tile grout lines)
    mx, my = max(6, int(sw * 0.08)), max(6, int(sh * 0.08))
    border_pixels = np.concatenate([
        small[:my, :, :].reshape(-1, 3),
        small[sh - my :, :, :].reshape(-1, 3),
        small[my : sh - my, :mx, :].reshape(-1, 3),
        small[my : sh - my, sw - mx :, :].reshape(-1, 3),
    ], axis=0).astype(np.float32)

    bg_median = np.median(border_pixels, axis=0)
    bg_dists = np.linalg.norm(border_pixels - bg_median, axis=1)
    bg_p85 = float(np.percentile(bg_dists, 85))
    color_thresh = max(28.0, bg_p85 * 1.45)

    # Lab color distance + saturation difference + interior Sobel edges
    rgb_f = small.astype(np.float32)
    dist_map = np.linalg.norm(rgb_f - bg_median, axis=2)

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    bg_hsv = cv2.cvtColor(bg_median.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
    sat_diff = np.maximum(0, hsv[:, :, 1].astype(np.int16) - int(bg_hsv[1]))

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 55, 150)

    # Center weight map to exclude thin edge-of-frame artifacts
    yy, xx = np.mgrid[0:sh, 0:sw]
    center_dist = np.hypot((xx - sw * 0.5) / (sw * 0.5), (yy - sh * 0.5) / (sh * 0.5))

    fg = ((dist_map > color_thresh) | (sat_diff > 34) | ((edges > 0) & (center_dist < 0.82))).astype(np.uint8) * 255

    # Erase thin floor tile seams / grout lines with morphological opening, then close interior gaps
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close, iterations=2)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, connectivity=8)
    best_bbox = None
    best_score = 0.0
    img_area = float(sw * sh)

    for lbl in range(1, num_labels):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area < img_area * 0.025 or area > img_area * 0.94:
            continue
        cx, cy = centroids[lbl]
        cd = float(np.hypot((cx - sw * 0.5) / (sw * 0.5), (cy - sh * 0.5) / (sh * 0.5)))
        center_weight = max(0.15, 1.4 - cd)
        score = area * center_weight
        if score > best_score:
            best_score = score
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            best_bbox = [bx, by, bx + bw, by + bh]

    if best_bbox is None:
        # Safe central 72% inspection ROI when object fills the whole frame
        x1, y1 = int(w * 0.14), int(h * 0.14)
        x2, y2 = int(w * 0.86), int(h * 0.86)
        return [x1, y1, x2, y2], False

    # Map back to original image pixels with small 3% breathing padding
    inv = 1.0 / scale
    x1 = int(best_bbox[0] * inv)
    y1 = int(best_bbox[1] * inv)
    x2 = int(best_bbox[2] * inv)
    y2 = int(best_bbox[3] * inv)
    pad_x = int((x2 - x1) * 0.03)
    pad_y = int((y2 - y1) * 0.03)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w - 1, x2 + pad_x)
    y2 = min(h - 1, y2 + pad_y)
    return [x1, y1, x2, y2], True


class PatchCoreDetector:
    """Primary Anomaly Detection Engine built on Anomalib PatchCore (wide_resnet50_2)."""

    def __init__(self) -> None:
        self.backbone = "wide_resnet50_2"
        self.layers = ("layer2", "layer3")
        self.image_size = 256
        self.num_neighbors = 9
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._anomalib_version = self._detect_anomalib()
        self._model = None
        self._meta: Dict[str, Any] = {}
        self._loaded_mtime: float = 0.0

    @staticmethod
    def _detect_anomalib() -> str:
        try:
            import anomalib
            return str(getattr(anomalib, "__version__", "installed"))
        except Exception:
            return ""

    @property
    def anomalib_available(self) -> bool:
        return bool(self._anomalib_version)

    @property
    def anomalib_version(self) -> str:
        return self._anomalib_version

    def _create_fresh_model(self):
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel

        model = PatchcoreModel(
            layers=self.layers,
            backbone=self.backbone,
            pre_trained=True,
            num_neighbors=self.num_neighbors,
        )
        return model.to(self.device)

    def _preprocess_crop(self, crop_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return tensor

    def _augment_ok_crop(self, crop_bgr: np.ndarray) -> List[np.ndarray]:
        """Generate mild phone-handheld variations (slight brightness/zoom/tilt) for robust OK memory bank."""
        h, w = crop_bgr.shape[:2]
        variants = [crop_bgr]
        # Slight brightness shifts
        variants.append(cv2.convertScaleAbs(crop_bgr, alpha=1.08, beta=8))
        variants.append(cv2.convertScaleAbs(crop_bgr, alpha=0.92, beta=-8))
        # Slight 4% zoom-in crop
        dx, dy = max(2, int(w * 0.04)), max(2, int(h * 0.04))
        if w > dx * 3 and h > dy * 3:
            variants.append(crop_bgr[dy : h - dy, dx : w - dx])
        # Slight +-3 degree handheld tilt
        center = (w / 2.0, h / 2.0)
        for angle in (-3.0, 3.0):
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rot = cv2.warpAffine(crop_bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            variants.append(rot)
        return variants

    def is_ready(self) -> Tuple[bool, str]:
        if not self.anomalib_available:
            return False, "anomalib library is not installed."
        if not PATCHCORE_CKPT_PATH.exists():
            return (
                False,
                "ยังไม่ได้เทรนโมเดล PatchCore (wide_resnet50_2) — กรุณาเพิ่มรูปสินค้าปกติ (OK) ในหน้า Settings แล้วกดเทรน",
            )
        return True, f"PatchCore ({self.backbone} · anomalib {self._anomalib_version}) Ready"

    def invalidate_cache(self) -> None:
        self._model = None
        self._meta = {}
        self._loaded_mtime = 0.0

    def _ensure_loaded(self) -> bool:
        if not PATCHCORE_CKPT_PATH.exists():
            return False
        mtime = PATCHCORE_CKPT_PATH.stat().st_mtime
        if self._model is not None and mtime == self._loaded_mtime:
            return True
        ckpt = torch.load(str(PATCHCORE_CKPT_PATH), map_location=self.device, weights_only=False)
        model = self._create_fresh_model()
        model.memory_bank = ckpt["memory_bank"].to(self.device)
        model.eval()
        self._model = model
        self._meta = ckpt.get("meta", {})
        self._loaded_mtime = mtime
        return True

    def get_model_info(self) -> Dict[str, Any]:
        ready, msg = self.is_ready()
        if ready and not self._meta:
            try:
                ckpt = torch.load(str(PATCHCORE_CKPT_PATH), map_location="cpu", weights_only=False)
                self._meta = ckpt.get("meta", {})
            except Exception:
                pass
        return {
            "ready": ready,
            "message": msg,
            "anomalib_version": self._anomalib_version,
            "backbone": self.backbone,
            "layers": list(self.layers),
            "device": str(self.device),
            "checkpoint": PATCHCORE_CKPT_PATH.name if PATCHCORE_CKPT_PATH.exists() else "",
            "meta": self._meta,
        }

    # ------------------------------------------------------------------
    # TRAIN PatchCore (wide_resnet50_2 on Anomalib) — Zero Box Drawing!
    # ------------------------------------------------------------------
    def train(
        self,
        ok_image_paths: List[str],
        ng_image_paths: Optional[List[str]] = None,
        coreset_sampling_ratio: float = 0.12,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        if not self.anomalib_available:
            raise RuntimeError("anomalib is not installed. Run: pip install anomalib")
        if len(ok_image_paths) < 1:
            raise ValueError("ต้องมีภาพสินค้าปกติ (OK) อย่างน้อย 1 ภาพสำหรับเทรน PatchCore")

        if progress_cb:
            progress_cb(12, f"กำลังโหลด PatchCore ({self.backbone}) บน Anomalib {self._anomalib_version}...")

        model = self._create_fresh_model()
        model.train()
        model.embedding_store.clear()

        ok_crops: List[np.ndarray] = []
        total_ok = len(ok_image_paths)

        for idx, p in enumerate(ok_image_paths):
            img = cv2.imread(str(p))
            if img is None:
                continue
            bbox, _ = isolate_foreground_object(img)
            x1, y1, x2, y2 = bbox
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                crop = img
            ok_crops.append(crop)

            for aug in self._augment_ok_crop(crop):
                tensor = self._preprocess_crop(aug)
                with torch.no_grad():
                    _ = model(tensor)

            if progress_cb:
                pct = 15 + int(((idx + 1) / float(max(1, total_ok))) * 45)
                progress_cb(pct, f"สกัด Patch Embeddings ({self.backbone}) จากภาพ OK {idx + 1}/{total_ok}...")

        if not ok_crops:
            raise ValueError("ไม่พบภาพ OK ที่สามารถอ่านได้")

        if progress_cb:
            progress_cb(65, "กำลังทำ K-Center Greedy Coreset Subsampling สร้าง Memory Bank...")

        # Adjust sampling ratio so coreset stays fast on CPU (~1500-4000 memory vectors)
        total_vecs = sum(t.shape[0] for t in model.embedding_store)
        effective_ratio = min(coreset_sampling_ratio, max(0.05, 2200.0 / float(max(1, total_vecs))))
        with torch.no_grad():
            model.subsample_embedding(sampling_ratio=effective_ratio)

        # Auto-Calibrate Image & Pixel Thresholds using OK images (+ optional NG images!)
        if progress_cb:
            progress_cb(80, "กำลังคำนวณเกณฑ์ Threshold อัตโนมัติ (Auto-Calibration)...")

        model.eval()
        ok_scores: List[float] = []
        ok_pixel_peaks: List[float] = []

        for crop in ok_crops:
            # Score slightly perturbed OK views (mild 3% shift / brightness) so threshold reflects real handheld OK variance!
            h, w = crop.shape[:2]
            dx, dy = max(2, int(w * 0.03)), max(2, int(h * 0.03))
            eval_views = [crop, cv2.convertScaleAbs(crop, alpha=1.06, beta=5)]
            if w > dx * 4 and h > dy * 4:
                eval_views.append(crop[dy : h - dy, dx : w - dx])
            for v in eval_views:
                with torch.no_grad():
                    out = model(self._preprocess_crop(v))
                amap = out.anomaly_map.squeeze().cpu().numpy()
                score = float(out.pred_score.squeeze().cpu().item())
                ok_scores.append(score)
                # Interior 92% pixel peak (ignore outer border padding)
                mh, mw = amap.shape
                pad = max(4, int(mh * 0.04))
                ok_pixel_peaks.append(float(np.percentile(amap[pad : mh - pad, pad : mw - pad], 99.2)))

        ng_scores: List[float] = []
        ng_pixel_peaks: List[float] = []
        for p in (ng_image_paths or []):
            img = cv2.imread(str(p))
            if img is None:
                continue
            bbox, _ = isolate_foreground_object(img)
            x1, y1, x2, y2 = bbox
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                crop = img
            with torch.no_grad():
                out = model(self._preprocess_crop(crop))
            amap = out.anomaly_map.squeeze().cpu().numpy()
            score = float(out.pred_score.squeeze().cpu().item())
            mh, mw = amap.shape
            pad = max(4, int(mh * 0.04))
            ng_scores.append(score)
            ng_pixel_peaks.append(float(np.percentile(amap[pad : mh - pad, pad : mw - pad], 99.5)))

        ok_score_max = float(max(ok_scores))
        ok_score_mean = float(np.mean(ok_scores))
        ok_pix_max = float(max(ok_pixel_peaks))

        if ng_scores and float(np.median(ng_scores)) > ok_score_max * 1.05:
            ng_low = float(np.percentile(ng_scores, 20))
            image_threshold = float(ok_score_max + (ng_low - ok_score_max) * 0.45)
        else:
            image_threshold = float(ok_score_max * 1.24)

        if ng_pixel_peaks and float(np.median(ng_pixel_peaks)) > ok_pix_max * 1.05:
            ng_pix_low = float(np.percentile(ng_pixel_peaks, 20))
            pixel_threshold = float(ok_pix_max + (ng_pix_low - ok_pix_max) * 0.42)
        else:
            pixel_threshold = float(ok_pix_max * 1.22)

        meta = {
            "engine": "anomalib_patchcore",
            "anomalib_version": self._anomalib_version,
            "backbone": self.backbone,
            "layers": list(self.layers),
            "image_size": self.image_size,
            "ok_sample_count": len(ok_crops),
            "ng_sample_count": len(ng_scores),
            "memory_bank_shape": list(model.memory_bank.shape),
            "ok_score_mean": round(ok_score_mean, 4),
            "ok_score_max": round(ok_score_max, 4),
            "image_threshold": round(image_threshold, 4),
            "pixel_threshold": round(pixel_threshold, 4),
            "trained_at": utc_now_iso(),
        }

        if progress_cb:
            progress_cb(94, "กำลังบันทึกไฟล์ weights/patchcore_wide_resnet50_2.pt...")

        PATCHCORE_CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "memory_bank": model.memory_bank.detach().cpu(),
                "meta": meta,
            },
            str(PATCHCORE_CKPT_PATH),
        )

        self._model = model
        self._meta = meta
        self._loaded_mtime = PATCHCORE_CKPT_PATH.stat().st_mtime

        if progress_cb:
            progress_cb(100, "เทรน PatchCore (wide_resnet50_2) เสร็จสมบูรณ์พร้อมใช้งาน!")

        return meta

    # ------------------------------------------------------------------
    # PREDICT with PatchCore (wide_resnet50_2) -> OK/NOK Boxes + Heatmap
    # ------------------------------------------------------------------
    def predict(
        self,
        image_bgr: np.ndarray,
        sensitivity: float = 0.55,
    ) -> Dict[str, Any]:
        ready, msg = self.is_ready()
        if not ready or not self._ensure_loaded():
            return {
                "model_ready": False,
                "model_name": "",
                "status_message": msg,
                "detections": [],
                "defect_count": 0,
                "ok_count": 0,
                "avg_confidence": 0.0,
                "anomaly_score": 0.0,
                "image_threshold": 0.0,
                "heatmap_bgr": None,
            }

        assert self._model is not None
        h, w = image_bgr.shape[:2]

        # 1. Isolate ONLY the foreground product (ignores floor tiles / table background!)
        fg_bbox, fg_found = isolate_foreground_object(image_bgr)
        fx1, fy1, fx2, fy2 = fg_bbox
        crop = image_bgr[fy1:fy2, fx1:fx2]
        if crop.size == 0:
            crop = image_bgr
            fx1, fy1, fx2, fy2 = 0, 0, w - 1, h - 1
        ch, cw = crop.shape[:2]

        # 2. Run Anomalib PatchCore (wide_resnet50_2) forward pass
        tensor = self._preprocess_crop(crop)
        with torch.no_grad():
            output = self._model(tensor)

        raw_score = float(output.pred_score.squeeze().cpu().item())
        amap_small = output.anomaly_map.squeeze().cpu().numpy().astype(np.float32)

        # Sensitivity slider (0.55 = neutral default; higher = stricter/lower threshold)
        sens_factor = float(np.clip(1.0 - (sensitivity - 0.55) * 0.45, 0.72, 1.32))
        img_thresh = float(self._meta.get("image_threshold", 10.0)) * sens_factor
        pix_thresh = float(self._meta.get("pixel_threshold", 10.0)) * sens_factor
        ok_mean = float(self._meta.get("ok_score_mean", img_thresh * 0.6))

        # Resize pixel anomaly map to the exact foreground crop size
        amap_crop = cv2.resize(amap_small, (cw, ch), interpolation=cv2.INTER_CUBIC)
        # Mask out extreme 4% edge border inside crop to prevent crop-boundary artifacts
        pad_x = max(3, int(cw * 0.04))
        pad_y = max(3, int(ch * 0.04))
        interior_mask = np.zeros((ch, cw), dtype=np.uint8)
        interior_mask[pad_y : max(pad_y + 1, ch - pad_y), pad_x : max(pad_x + 1, cw - pad_x)] = 255

        # 3. Extract defect hotspot bounding boxes strictly inside foreground product
        binary_def = ((amap_crop >= pix_thresh) & (interior_mask > 0)).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        binary_def = cv2.morphologyEx(binary_def, cv2.MORPH_OPEN, k, iterations=1)
        binary_def = cv2.morphologyEx(binary_def, cv2.MORPH_CLOSE, k, iterations=2)

        contours, _ = cv2.findContours(binary_def, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        crop_area = float(cw * ch)
        detections: List[Dict[str, Any]] = []

        for c in contours:
            area = float(cv2.contourArea(c))
            if area < max(90.0, crop_area * 0.0025):
                continue
            rx, ry, rbw, rbh = cv2.boundingRect(c)
            peak_val = float(np.max(amap_crop[ry : ry + rbh, rx : rx + rbw]))
            ratio = peak_val / max(1e-5, pix_thresh)
            conf = round(float(np.clip(0.55 + (ratio - 1.0) * 0.45, 0.56, 0.98)), 4)

            gx1, gy1 = float(fx1 + rx), float(fy1 + ry)
            gx2, gy2 = float(fx1 + rx + rbw), float(fy1 + ry + rbh)
            detections.append({
                "class_name": "Surface Defect",
                "status_tag": "NOK",
                "confidence": conf,
                "bbox": [round(gx1, 1), round(gy1, 1), round(gx2, 1), round(gy2, 1)],
                "area_px": round(float(rbw * rbh), 1),
                "source": "patchcore_wide_resnet50_2",
            })

        # Sort defects by confidence descending, cap top 10 clean boxes
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        detections = detections[:10]

        # If global image score exceeds threshold even without a discrete contour, highlight peak hotspot
        if not detections and raw_score >= img_thresh:
            masked_map = np.where(interior_mask > 0, amap_crop, 0.0)
            _, max_v, _, max_loc = cv2.minMaxLoc(masked_map)
            mx, my = max_loc
            hw, hh = max(24, int(cw * 0.14)), max(24, int(ch * 0.14))
            gx1 = float(max(fx1, fx1 + mx - hw))
            gy1 = float(max(fy1, fy1 + my - hh))
            gx2 = float(min(fx2, fx1 + mx + hw))
            gy2 = float(min(fy2, fy1 + my + hh))
            conf = round(float(np.clip(0.58 + ((raw_score / max(1e-5, img_thresh)) - 1.0) * 0.4, 0.58, 0.96)), 4)
            detections.append({
                "class_name": "Anomaly",
                "status_tag": "NOK",
                "confidence": conf,
                "bbox": [round(gx1, 1), round(gy1, 1), round(gx2, 1), round(gy2, 1)],
                "area_px": round(float((gx2 - gx1) * (gy2 - gy1)), 1),
                "source": "patchcore_wide_resnet50_2",
            })

        # If NO defects detected -> draw crisp Green OK bounding box strictly around the foreground product!
        if not detections:
            margin = max(0.0, (img_thresh - raw_score) / max(1e-5, img_thresh - ok_mean + 1e-3))
            ok_conf = round(float(np.clip(0.78 + margin * 0.19, 0.76, 0.98)), 4)
            detections.append({
                "class_name": "OK",
                "status_tag": "OK",
                "confidence": ok_conf,
                "bbox": [float(fx1), float(fy1), float(fx2), float(fy2)],
                "area_px": round(float(cw * ch), 1),
                "source": "patchcore_wide_resnet50_2",
            })

        # 4. Build clean Anomaly Heatmap overlay strictly on the foreground crop
        heatmap_bgr = self._render_heatmap_overlay(image_bgr, amap_crop, fg_bbox, ok_mean, pix_thresh)

        defect_cnt = sum(1 for d in detections if d["status_tag"] != "OK")
        ok_cnt = sum(1 for d in detections if d["status_tag"] == "OK")
        avg_conf = round(sum(d["confidence"] for d in detections) / len(detections), 4) if detections else 0.0

        return {
            "model_ready": True,
            "model_name": f"PatchCore ({self.backbone} · anomalib)",
            "status_message": "PatchCore wide_resnet50_2 inspection completed.",
            "detections": detections,
            "defect_count": defect_cnt,
            "ok_count": ok_cnt,
            "avg_confidence": avg_conf,
            "anomaly_score": round(raw_score, 4),
            "image_threshold": round(img_thresh, 4),
            "pixel_threshold": round(pix_thresh, 4),
            "foreground_bbox": fg_bbox,
            "foreground_isolated": fg_found,
            "heatmap_bgr": heatmap_bgr,
        }

    @staticmethod
    def _render_heatmap_overlay(
        image_bgr: np.ndarray,
        amap_crop: np.ndarray,
        fg_bbox: List[int],
        low_ref: float,
        pix_thresh: float,
    ) -> np.ndarray:
        out = image_bgr.copy()
        fx1, fy1, fx2, fy2 = fg_bbox
        # Normalize anomaly map so normal pixels stay cool/transparent and >= pix_thresh turn hot red/yellow
        lo = max(0.0, low_ref * 0.7)
        hi = max(lo + 1e-3, pix_thresh * 1.35)
        norm = np.clip((amap_crop - lo) / (hi - lo), 0.0, 1.0)
        heat_u8 = (norm * 255.0).astype(np.uint8)
        heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

        roi = out[fy1:fy2, fx1:fx2]
        if roi.shape[:2] == heat_color.shape[:2]:
            # Only blend regions with noticeable anomaly energy so clean zones remain clear
            alpha = np.clip((norm - 0.25) / 0.75, 0.0, 0.62)[:, :, np.newaxis]
            blended = (roi.astype(np.float32) * (1.0 - alpha) + heat_color.astype(np.float32) * alpha).astype(np.uint8)
            out[fy1:fy2, fx1:fx2] = blended
            cv2.rectangle(out, (fx1, fy1), (fx2, fy2), (235, 99, 37), 2)
        return out


patchcore_detector = PatchCoreDetector()
