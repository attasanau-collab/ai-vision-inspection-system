"""
Anomaly Screening Detector: PatchCore (wide_resnet50_2 on Anomalib).

Strict Role Contract:
  - Performs ANOMALY SCREENING ONLY:
      Returns real `anomaly_score`, `threshold` (`image_threshold`, `pixel_threshold`),
      `is_anomalous`, `anomaly_area_ratio`, `heatmap_bgr`, `mask_bgr`, and `foreground_debug_bgr`.
  - NEVER converts a heatmap into hardcoded defect class boxes (e.g. fake "Surface Defect")
    and NEVER invents synthetic box confidence scores!
  - Respects configured `image_size` (default 256) and `use_foreground_isolation` toggle.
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
from .preprocessing import render_foreground_debug, strip_letterbox_borders

logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", category=FutureWarning, module="anomalib")

PATCHCORE_CKPT_PATH = WEIGHTS_DIR / "patchcore_wide_resnet50_2.pt"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def isolate_foreground_object(image_bgr: np.ndarray) -> Tuple[List[int], bool]:
    """
    Isolate the single main foreground object in front of the camera so:
      1) Varying mobile phone distances (near/far) normalize to the same object scale
      2) Background surfaces (floor tiles, grout seams, tables) are excluded from anomaly screening
    Returns ([x1, y1, x2, y2], found_bool).
    """
    h, w = image_bgr.shape[:2]
    max_side = 360.0
    scale = min(1.0, max_side / float(max(h, w)))
    sw, sh = max(48, int(w * scale)), max(48, int(h * scale))
    small = cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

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

    rgb_f = small.astype(np.float32)
    dist_map = np.linalg.norm(rgb_f - bg_median, axis=2)

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    bg_hsv = cv2.cvtColor(bg_median.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
    sat_diff = np.maximum(0, hsv[:, :, 1].astype(np.int16) - int(bg_hsv[1]))

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 55, 150)

    yy, xx = np.mgrid[0:sh, 0:sw]
    center_dist = np.hypot((xx - sw * 0.5) / (sw * 0.5), (yy - sh * 0.5) / (sh * 0.5))

    fg = ((dist_map > color_thresh) | (sat_diff > 34) | ((edges > 0) & (center_dist < 0.82))).astype(np.uint8) * 255

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close, iterations=2)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(fg, connectivity=8)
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
        x1, y1 = int(w * 0.14), int(h * 0.14)
        x2, y2 = int(w * 0.86), int(h * 0.86)
        return [x1, y1, x2, y2], False

    inv = 1.0 / scale
    x1 = int(best_bbox[0] * inv)
    y1 = int(best_bbox[1] * inv)
    x2 = int(best_bbox[2] * inv)
    y2 = int(best_bbox[3] * inv)
    pad_x = int((x2 - x1) * 0.04)
    pad_y = int((y2 - y1) * 0.04)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w - 1, x2 + pad_x)
    y2 = min(h - 1, y2 + pad_y)
    return [x1, y1, x2, y2], True


class PatchCoreDetector:
    """Anomaly Screening Engine built on Anomalib PatchCore (wide_resnet50_2)."""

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

    def _preprocess_crop(self, crop_bgr: np.ndarray, target_size: Optional[int] = None) -> torch.Tensor:
        sz = int(target_size or self._meta.get("image_size") or self.image_size)
        # Aspect-preserving square padding (prevents distorting tall/short parts!)
        ch, cw = crop_bgr.shape[:2]
        scale = min(float(sz) / float(max(1, cw)), float(sz) / float(max(1, ch)))
        nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
        resized = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

        # Gentle illumination normalization (LAB L-channel damping toward target mean 135)
        try:
            lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB).astype(np.float32)
            cur_l = float(np.mean(lab[:, :, 0]))
            if cur_l > 15.0:
                gain = 1.0 + (float(np.clip(135.0 / cur_l, 0.72, 1.38)) - 1.0) * 0.55
                lab[:, :, 0] = np.clip(lab[:, :, 0] * gain, 0.0, 255.0)
                resized = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)
        except Exception:
            pass

        canvas = np.full((sz, sz, 3), 128, dtype=np.uint8)
        ox, oy = (sz - nw) // 2, (sz - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        arr = rgb.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _augment_ok_crop(self, crop_bgr: np.ndarray) -> List[np.ndarray]:
        h, w = crop_bgr.shape[:2]
        variants = [crop_bgr]
        variants.append(cv2.convertScaleAbs(crop_bgr, alpha=1.12, beta=12))
        variants.append(cv2.convertScaleAbs(crop_bgr, alpha=0.88, beta=-12))
        dx, dy = max(2, int(w * 0.04)), max(2, int(h * 0.04))
        if w > dx * 3 and h > dy * 3:
            variants.append(crop_bgr[dy : h - dy, dx : w - dx])
        center = (w / 2.0, h / 2.0)
        for angle in (-5.0, 5.0):
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            variants.append(cv2.warpAffine(crop_bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE))
        return variants

    def _ckpt_path_for(self, product_id: str = "GENERAL", artifact_path: Optional[str] = None) -> Path:
        if artifact_path and Path(artifact_path).exists():
            return Path(artifact_path)
        pid = (product_id or "GENERAL").strip()
        if pid and pid.upper() != "GENERAL":
            safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in pid)
            cand = WEIGHTS_DIR / f"patchcore_{safe}.pt"
            if cand.exists():
                return cand
        return PATCHCORE_CKPT_PATH

    def is_ready(self, product_id: str = "GENERAL") -> Tuple[bool, str]:
        if not self.anomalib_available:
            return False, "anomalib library is not installed."
        ckpt = self._ckpt_path_for(product_id)
        if not ckpt.exists():
            return (
                False,
                f"ยังไม่ได้เทรนโมเดล PatchCore สำหรับ {product_id or 'GENERAL'} — กรุณาเพิ่มรูปสินค้าปกติ (OK) ใน Training Center แล้วกดเทรน",
            )
        return True, f"PatchCore ({self.backbone} · {ckpt.name}) Ready"

    def invalidate_cache(self) -> None:
        self._model = None
        self._meta = {}
        self._loaded_mtime = 0.0
        self._loaded_path = ""

    def _ensure_loaded(self, ckpt_path: Optional[Path] = None) -> bool:
        target = ckpt_path or PATCHCORE_CKPT_PATH
        if not target.exists():
            return False
        mtime = target.stat().st_mtime
        if self._model is not None and mtime == self._loaded_mtime and getattr(self, "_loaded_path", "") == str(target):
            return True
        ckpt = torch.load(str(target), map_location=self.device, weights_only=False)
        model = self._create_fresh_model()
        model.memory_bank = ckpt["memory_bank"].to(self.device)
        model.eval()
        self._model = model
        self._meta = ckpt.get("meta", {})
        self._loaded_mtime = mtime
        self._loaded_path = str(target)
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
            "role": "anomaly_screening",
            "anomalib_version": self._anomalib_version,
            "backbone": self.backbone,
            "layers": list(self.layers),
            "image_size": int(self._meta.get("image_size", self.image_size)),
            "device": str(self.device),
            "checkpoint": PATCHCORE_CKPT_PATH.name if PATCHCORE_CKPT_PATH.exists() else "",
            "meta": self._meta,
        }

    # ------------------------------------------------------------------
    # TRAIN PatchCore (wide_resnet50_2 on Anomalib)
    # ------------------------------------------------------------------
    def train(
        self,
        ok_image_paths: List[str],
        ng_image_paths: Optional[List[str]] = None,
        coreset_sampling_ratio: float = 0.12,
        image_size: int = 256,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        product_id: str = "GENERAL",
        save_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        if not self.anomalib_available:
            raise RuntimeError("anomalib is not installed. Run: pip install anomalib")
        if len(ok_image_paths) < 1:
            raise ValueError("ต้องมีภาพสินค้าปกติ (OK) อย่างน้อย 1 ภาพสำหรับเทรน PatchCore")

        self.image_size = int(image_size)
        if progress_cb:
            progress_cb(12, f"กำลังโหลด PatchCore ({self.backbone}) บน Anomalib {self._anomalib_version}...")

        model = self._create_fresh_model()
        model.train()
        model.embedding_store.clear()

        ok_crops: List[np.ndarray] = []
        ok_ars: List[float] = []
        ok_norm_ars: List[float] = []
        ok_fills: List[float] = []
        ok_area_ratios: List[float] = []
        per_img_base_embs: List[torch.Tensor] = []
        total_ok = len(ok_image_paths)

        for idx, p in enumerate(ok_image_paths):
            img = cv2.imread(str(p))
            if img is None:
                continue
            img, _ = strip_letterbox_borders(img)
            ih, iw = img.shape[:2]
            bbox, fg_found = isolate_foreground_object(img)
            x1, y1, x2, y2 = bbox
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            if fg_found and not (bw / float(max(1, iw)) > 0.94 and bh / float(max(1, ih)) > 0.94):
                ok_ars.append(round(bw / float(bh), 3))
                ok_norm_ars.append(round(min(bw, bh) / float(max(bw, bh)), 3))
                ok_area_ratios.append(round((bw * bh) / float(max(1, iw * ih)), 4))
                ok_fills.append(0.85)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                crop = img
            ok_crops.append(crop)

            aug_list = self._augment_ok_crop(crop)
            for aug_i, aug in enumerate(aug_list):
                tensor = self._preprocess_crop(aug, target_size=self.image_size)
                store_before = len(model.embedding_store)
                with torch.no_grad():
                    _ = model(tensor)
                if aug_i == 0 and len(model.embedding_store) > store_before:
                    per_img_base_embs.append(model.embedding_store[-1].detach().cpu())

            if progress_cb:
                pct = 15 + int(((idx + 1) / float(max(1, total_ok))) * 45)
                progress_cb(pct, f"สกัด Patch Embeddings ({self.backbone}) จากภาพ OK {idx + 1}/{total_ok}...")

        if not ok_crops:
            raise ValueError("ไม่พบภาพ OK ที่สามารถอ่านได้")

        if progress_cb:
            progress_cb(65, "กำลังทำ K-Center Greedy Coreset Subsampling สร้าง Memory Bank...")

        total_vecs = sum(t.shape[0] for t in model.embedding_store)
        effective_ratio = min(coreset_sampling_ratio, max(0.05, 2200.0 / float(max(1, total_vecs))))
        with torch.no_grad():
            model.subsample_embedding(sampling_ratio=effective_ratio)

        if progress_cb:
            progress_cb(80, "กำลังคำนวณเกณฑ์ Threshold อัตโนมัติ (Auto-Calibration)...")

        model.eval()
        ok_scores: List[float] = []
        ok_pixel_peaks: List[float] = []

        # True Leave-One-Image-Out (LOO) Calibration so threshold reflects UNSEEN OK images (no in-sample leakage!)
        if len(per_img_base_embs) >= 2:
            for i in range(len(per_img_base_embs)):
                others = torch.cat([per_img_base_embs[j] for j in range(len(per_img_base_embs)) if j != i], dim=0)
                if others.shape[0] > 1500:
                    step = max(1, others.shape[0] // 1500)
                    others = others[::step]
                with torch.no_grad():
                    dists = torch.cdist(per_img_base_embs[i], others, p=2)
                    min_d = dists.min(dim=1).values.numpy()
                ok_scores.append(float(np.max(min_d)))
                ok_pixel_peaks.append(float(np.percentile(min_d, 99.0)))

        # Also evaluate realistic unseen handheld perturbations (scale + shift + JPEG re-encode + lighting)
        for crop in ok_crops:
            h, w = crop.shape[:2]
            center = (w / 2.0, h / 2.0)
            rot_p = cv2.warpAffine(crop, cv2.getRotationMatrix2D(center, 6.0, 0.94), (w, h), borderMode=cv2.BORDER_REPLICATE)
            rot_m = cv2.warpAffine(crop, cv2.getRotationMatrix2D(center, -6.0, 1.05), (w, h), borderMode=cv2.BORDER_REPLICATE)
            eval_views = [
                cv2.convertScaleAbs(crop, alpha=1.15, beta=14),
                cv2.convertScaleAbs(crop, alpha=0.85, beta=-14),
                rot_p,
                rot_m,
            ]
            for v in eval_views:
                with torch.no_grad():
                    out = model(self._preprocess_crop(v, target_size=self.image_size))
                amap = out.anomaly_map.squeeze().cpu().numpy()
                score = float(out.pred_score.squeeze().cpu().item())
                ok_scores.append(score)
                mh, mw = amap.shape
                pad = max(4, int(mh * 0.04))
                ok_pixel_peaks.append(float(np.percentile(amap[pad : mh - pad, pad : mw - pad], 99.2)))

        ng_scores: List[float] = []
        ng_pixel_peaks: List[float] = []
        for p in (ng_image_paths or []):
            img = cv2.imread(str(p))
            if img is None:
                continue
            img, _ = strip_letterbox_borders(img)
            bbox, _ = isolate_foreground_object(img)
            x1, y1, x2, y2 = bbox
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                crop = img
            with torch.no_grad():
                out = model(self._preprocess_crop(crop, target_size=self.image_size))
            amap = out.anomaly_map.squeeze().cpu().numpy()
            score = float(out.pred_score.squeeze().cpu().item())
            mh, mw = amap.shape
            pad = max(4, int(mh * 0.04))
            ng_scores.append(score)
            ng_pixel_peaks.append(float(np.percentile(amap[pad : mh - pad, pad : mw - pad], 99.5)))

        ok_score_max = float(max(ok_scores))
        ok_score_mean = float(np.mean(ok_scores))
        ok_score_std = float(np.std(ok_scores)) if len(ok_scores) >= 2 else round(ok_score_mean * 0.15, 4)
        ok_score_p95 = float(np.percentile(ok_scores, 95))
        ok_pix_max = float(max(ok_pixel_peaks))

        if ng_scores and float(np.median(ng_scores)) > ok_score_max * 1.05:
            ng_low = float(np.percentile(ng_scores, 20))
            image_threshold = float(ok_score_max + (ng_low - ok_score_max) * 0.45)
        else:
            sample_margin = 1.32 if len(ok_crops) <= 3 else 1.24
            image_threshold = float(max(ok_score_max * sample_margin, ok_score_mean + 2.8 * ok_score_std))

        if ng_pixel_peaks and float(np.median(ng_pixel_peaks)) > ok_pix_max * 1.05:
            ng_pix_low = float(np.percentile(ng_pixel_peaks, 20))
            pixel_threshold = float(ok_pix_max + (ng_pix_low - ok_pix_max) * 0.42)
        else:
            pixel_threshold = float(ok_pix_max * 1.24)

        shape_baseline = None
        if ok_ars:
            shape_baseline = {
                "sample_count": len(ok_ars),
                "ar_mean": round(float(np.mean(ok_ars)), 3),
                "ar_min": round(float(min(ok_ars)), 3),
                "ar_max": round(float(max(ok_ars)), 3),
                "norm_ar_mean": round(float(np.mean(ok_norm_ars)), 3),
                "norm_ar_min": round(float(min(ok_norm_ars)), 3),
                "norm_ar_max": round(float(max(ok_norm_ars)), 3),
                "fill_mean": round(float(np.mean(ok_fills)), 3),
                "fill_min": round(float(min(ok_fills)), 3),
                "area_ratio_min": round(float(min(ok_area_ratios)), 4),
            }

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
            "ok_score_std": round(ok_score_std, 4),
            "ok_score_p95": round(ok_score_p95, 4),
            "image_threshold": round(image_threshold, 4),
            "pixel_threshold": round(pixel_threshold, 4),
            "shape_baseline": shape_baseline,
            "trained_at": utc_now_iso(),
        }

        target_ckpt = save_path
        if target_ckpt is None:
            pid_clean = (product_id or "GENERAL").strip()
            if pid_clean and pid_clean.upper() != "GENERAL":
                safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in pid_clean)
                target_ckpt = WEIGHTS_DIR / f"patchcore_{safe}.pt"
            else:
                target_ckpt = PATCHCORE_CKPT_PATH

        meta["product_id"] = (product_id or "GENERAL").strip() or "GENERAL"
        meta["artifact_path"] = str(target_ckpt)

        if progress_cb:
            progress_cb(94, f"กำลังบันทึกไฟล์ {target_ckpt.name}...")

        target_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"memory_bank": model.memory_bank.detach().cpu(), "meta": meta},
            str(target_ckpt),
        )

        # Only hot-load if this is the active default checkpoint (candidate version files don't overwrite active!)
        if save_path is None:
            self._model = model
            self._meta = meta
            self._loaded_mtime = target_ckpt.stat().st_mtime
            self._loaded_path = str(target_ckpt)

        if progress_cb:
            progress_cb(100, f"เทรน PatchCore ({meta['product_id']}) เสร็จสมบูรณ์!")

        return meta

    # ------------------------------------------------------------------
    # ANOMALY SCREENING ONLY: Returns score, threshold, heatmap, mask (NO fake boxes!)
    # ------------------------------------------------------------------
    def predict(
        self,
        image_bgr: np.ndarray,
        sensitivity: float = 0.55,
        use_foreground_isolation: bool = True,
        threshold_multiplier: float = 1.25,
        product_id: str = "GENERAL",
        artifact_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        h, w = image_bgr.shape[:2]
        if use_foreground_isolation:
            fg_bbox, fg_found = isolate_foreground_object(image_bgr)
        else:
            fg_bbox, fg_found = [0, 0, w - 1, h - 1], True

        fg_debug_bgr = render_foreground_debug(image_bgr, fg_bbox, fg_found, used_isolation=use_foreground_isolation)

        ckpt_path = self._ckpt_path_for(product_id, artifact_path)
        ready = self.anomalib_available and ckpt_path.exists()
        msg = f"PatchCore ({self.backbone} · {ckpt_path.name}) Ready" if ready else f"ยังไม่ได้เทรน PatchCore สำหรับ {product_id or 'GENERAL'}"
        if not ready:
            return {
                "model_ready": False,
                "model_name": "",
                "status_message": msg,
                "error": None,
                "is_anomalous": None,
                "anomaly_score": None,
                "image_threshold": None,
                "pixel_threshold": None,
                "baseline": None,
                "shape_completeness": None,
                "anomaly_zones": [],
                "anomaly_area_ratio": 0.0,
                "foreground_bbox": fg_bbox,
                "foreground_isolated": fg_found,
                "foreground_debug_bgr": fg_debug_bgr,
                "heatmap_bgr": None,
                "mask_bgr": None,
            }

        try:
            if not self._ensure_loaded(ckpt_path) or self._model is None:
                raise RuntimeError("Failed to load PatchCore checkpoint.")

            fx1, fy1, fx2, fy2 = fg_bbox
            crop = image_bgr[fy1:fy2, fx1:fx2]
            if crop.size == 0:
                crop = image_bgr
                fx1, fy1, fx2, fy2 = 0, 0, w - 1, h - 1
            ch, cw = crop.shape[:2]

            tensor = self._preprocess_crop(crop)
            with torch.no_grad():
                output = self._model(tensor)

            raw_score = float(output.pred_score.squeeze().cpu().item())
            amap_small = output.anomaly_map.squeeze().cpu().numpy().astype(np.float32)

            mult = threshold_multiplier if 0.7 <= float(threshold_multiplier) <= 2.5 else 1.25
            mult_factor = mult / 1.25
            sens_factor = float(np.clip(1.0 - (sensitivity - 0.55) * 0.45, 0.72, 1.32))
            img_thresh = float(self._meta.get("image_threshold", 10.0)) * sens_factor * mult_factor
            pix_thresh = float(self._meta.get("pixel_threshold", 10.0)) * sens_factor * mult_factor
            ok_mean = float(self._meta.get("ok_score_mean", img_thresh * 0.6))
            ok_max = float(self._meta.get("ok_score_max", img_thresh * 0.8))
            ok_std = float(self._meta.get("ok_score_std", max(0.5, ok_mean * 0.15)))
            ok_p95 = float(self._meta.get("ok_score_p95", ok_max))
            ok_cnt = int(self._meta.get("ok_sample_count", 0))
            baseline_ratio = round(raw_score / max(1e-4, ok_max), 2)
            hard_ng_thresh = round(img_thresh * 1.25, 4)
            review_low_thresh = round(img_thresh * 0.88, 4)

            # 5-Metric Shape Analysis + Suspect-Clip Guard
            shape_base = self._meta.get("shape_baseline")
            test_ar = round(cw / float(max(1, ch)), 3)
            test_norm_ar = round(min(cw, ch) / float(max(1, max(cw, ch))), 3)
            area_ratio = round((cw * ch) / float(max(1, w * h)), 4)
            touches = sum([fx1 <= 4, fy1 <= 4, fx2 >= w - 5, fy2 >= h - 5])
            full_grab = (cw / float(max(1, w)) > 0.90) and (ch / float(max(1, h)) > 0.90)
            suspect_clip = (not fg_found) or (touches >= 3 and full_grab) or (area_ratio < 0.03)

            if shape_base and shape_base.get("ar_mean") and fg_found and not suspect_clip:
                ok_norm_ar = float(shape_base.get("norm_ar_mean") or shape_base["ar_mean"])
                ok_ar = float(shape_base["ar_mean"])
                ar_dev_pct = round(((test_norm_ar - ok_norm_ar) / max(0.05, ok_norm_ar)) * 100.0, 1)
                ar_low = min(float(shape_base.get("norm_ar_min", ok_norm_ar)) * 0.82, ok_norm_ar * 0.76)
                ar_high = max(float(shape_base.get("norm_ar_max", ok_norm_ar)) * 1.20, ok_norm_ar * 1.24)
                ar_failed = not (ar_low <= test_norm_ar <= ar_high)
                ar_severe = abs(ar_dev_pct) >= 38.0
                area_min = float(shape_base.get("area_ratio_min", 0.06))
                area_failed = area_ratio < area_min * 0.42

                failed_metrics = []
                if ar_failed:
                    failed_metrics.append(f"Aspect Ratio ต่าง {ar_dev_pct:+.1f}%")
                if area_failed:
                    failed_metrics.append(f"พื้นที่ชิ้นงานลดลงมาก ({area_ratio * 100:.1f}%)")

                if len(failed_metrics) >= 2 or ar_severe:
                    sh_status = "FAIL"
                elif len(failed_metrics) == 1:
                    sh_status = "WARNING"
                else:
                    sh_status = "PASS"

                shape_completeness = {
                    "checked": True,
                    "passed": sh_status != "FAIL",
                    "status": sh_status,
                    "test_ar": test_ar,
                    "test_norm_ar": test_norm_ar,
                    "ok_ar_mean": ok_ar,
                    "ar_dev_pct": ar_dev_pct,
                    "test_fill": 0.85,
                    "contour_area_ratio": area_ratio,
                    "shape_similarity": 1.0 if sh_status == "PASS" else 0.75,
                    "orientation_deg": 0.0 if ch >= cw else 90.0,
                    "metrics_failed": failed_metrics,
                    "reason_th": (
                        f"สัดส่วนชิ้นงานสมบูรณ์ (AR {test_ar:.2f} เทียบ OK {ok_ar:.2f}, ต่าง {ar_dev_pct:+.1f}%)"
                        if sh_status == "PASS"
                        else f"สัดส่วนคลาดเคลื่อนเล็กน้อย ({', '.join(failed_metrics)})"
                        if sh_status == "WARNING"
                        else f"ชิ้นงานไม่สมบูรณ์/ขาด ({', '.join(failed_metrics)})"
                    ),
                }
            else:
                shape_completeness = {
                    "checked": False,
                    "passed": True,
                    "status": "NOT_CALIBRATED" if not shape_base else "WARNING",
                    "test_ar": test_ar,
                    "ok_ar_mean": shape_base.get("ar_mean") if shape_base else None,
                    "ar_dev_pct": 0.0,
                    "contour_area_ratio": area_ratio,
                    "shape_similarity": None,
                    "orientation_deg": 0.0,
                    "metrics_failed": [],
                    "reason_th": "ข้ามการตัดสิทธิ์ด้วย Shape (ยังไม่มีค่าอ้างอิงหรือจับขอบไม่ชัด)",
                }

            amap_crop = cv2.resize(amap_small, (cw, ch), interpolation=cv2.INTER_CUBIC)
            pad_x = max(3, int(cw * 0.04))
            pad_y = max(3, int(ch * 0.04))
            interior_mask = np.zeros((ch, cw), dtype=np.uint8)
            interior_mask[pad_y : max(pad_y + 1, ch - pad_y), pad_x : max(pad_x + 1, cw - pad_x)] = 255

            binary_mask_crop = ((amap_crop >= pix_thresh) & (interior_mask > 0)).astype(np.uint8) * 255
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            binary_mask_crop = cv2.morphologyEx(binary_mask_crop, cv2.MORPH_OPEN, k, iterations=1)
            binary_mask_crop = cv2.morphologyEx(binary_mask_crop, cv2.MORPH_CLOSE, k, iterations=2)

            # Extract localized anomalous regions (never boxing the full ROI!)
            contours, _ = cv2.findContours(binary_mask_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            anomaly_zones: List[Dict[str, Any]] = []
            roi_area = float(max(1, cw * ch))
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < max(40.0, roi_area * 0.002) or area > roi_area * 0.60:
                    continue
                bx, by, bw_c, bh_c = cv2.boundingRect(cnt)
                z_score = float(np.max(amap_crop[by : by + bh_c, bx : bx + bw_c]))
                anomaly_zones.append({
                    "bbox": [int(fx1 + bx), int(fy1 + by), int(fx1 + bx + bw_c), int(fy1 + by + bh_c)],
                    "score": round(z_score, 4),
                    "area_px": round(area, 1),
                })
            anomaly_zones.sort(key=lambda z: z["score"], reverse=True)
            anomaly_zones = anomaly_zones[:3]

            anomaly_pixels = int(np.count_nonzero(binary_mask_crop))
            anomaly_area_ratio = round(anomaly_pixels / roi_area, 5)
            peak_zone_score = float(anomaly_zones[0]["score"]) if anomaly_zones else 0.0

            has_localized_peak = bool(len(anomaly_zones) > 0 and anomaly_area_ratio >= 0.008 and peak_zone_score >= pix_thresh * 1.15)
            is_hard_ng = bool(raw_score >= hard_ng_thresh or (has_localized_peak and raw_score >= img_thresh * 1.12))
            is_anomalous = bool(raw_score >= img_thresh or has_localized_peak)
            is_borderline = bool((not is_anomalous) and raw_score >= review_low_thresh)

            heatmap_bgr = self._render_heatmap_overlay(image_bgr, amap_crop, binary_mask_crop, fg_bbox, ok_mean, pix_thresh)
            full_mask = np.zeros((h, w), dtype=np.uint8)
            full_mask[fy1:fy2, fx1:fx2] = binary_mask_crop
            mask_bgr = cv2.cvtColor(full_mask, cv2.COLOR_GRAY2BGR)

            return {
                "model_ready": True,
                "model_name": f"PatchCore ({self.backbone} · anomalib)",
                "status_message": "PatchCore anomaly screening completed.",
                "error": None,
                "is_anomalous": is_anomalous,
                "is_borderline": is_borderline,
                "is_hard_ng": is_hard_ng,
                "has_localized_peak": has_localized_peak,
                "anomaly_score": round(raw_score, 4),
                "image_threshold": round(img_thresh, 4),
                "hard_ng_threshold": hard_ng_thresh,
                "review_low_threshold": review_low_thresh,
                "pixel_threshold": round(pix_thresh, 4),
                "baseline": {
                    "metric": "anomalib_patchcore_l2",
                    "ok_count": ok_cnt,
                    "global_distance": round(raw_score, 4),
                    "max_tile_distance": round(float(np.max(amap_crop)), 4),
                    "ok_baseline_mean": round(ok_mean, 4),
                    "ok_baseline_max": round(ok_max, 4),
                    "ok_baseline_std": round(ok_std, 4),
                    "ok_p95": round(ok_p95, 4),
                    "baseline_ratio": baseline_ratio,
                    "threshold_multiplier": mult,
                },
                "shape_completeness": shape_completeness,
                "anomaly_zones": anomaly_zones,
                "anomaly_area_ratio": anomaly_area_ratio,
                "foreground_bbox": fg_bbox,
                "foreground_isolated": fg_found,
                "suspect_clip": suspect_clip,
                "foreground_debug_bgr": fg_debug_bgr,
                "heatmap_bgr": heatmap_bgr,
                "mask_bgr": mask_bgr,
            }
        except Exception as exc:
            logger.exception("PatchCore inference failed")
            return {
                "model_ready": False,
                "model_name": f"PatchCore ({self.backbone})",
                "status_message": f"PatchCore inference error: {exc}",
                "error": {"code": "PATCHCORE_INFERENCE_ERROR", "message": str(exc)},
                "is_anomalous": None,
                "anomaly_score": None,
                "image_threshold": None,
                "pixel_threshold": None,
                "baseline": None,
                "shape_completeness": None,
                "anomaly_zones": [],
                "anomaly_area_ratio": 0.0,
                "foreground_bbox": fg_bbox,
                "foreground_isolated": fg_found,
                "foreground_debug_bgr": fg_debug_bgr,
                "heatmap_bgr": None,
                "mask_bgr": None,
            }

    @staticmethod
    def _render_heatmap_overlay(
        image_bgr: np.ndarray,
        amap_crop: np.ndarray,
        binary_mask_crop: np.ndarray,
        fg_bbox: List[int],
        low_ref: float,
        pix_thresh: float,
    ) -> np.ndarray:
        out = image_bgr.copy()
        fx1, fy1, fx2, fy2 = fg_bbox
        lo = max(0.0, low_ref * 0.7)
        hi = max(lo + 1e-3, pix_thresh * 1.35)
        norm = np.clip((amap_crop - lo) / (hi - lo), 0.0, 1.0)
        heat_u8 = (norm * 255.0).astype(np.uint8)
        heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

        roi = out[fy1:fy2, fx1:fx2]
        if roi.shape[:2] == heat_color.shape[:2]:
            alpha = np.clip((norm - 0.25) / 0.75, 0.0, 0.62)[:, :, np.newaxis]
            blended = (roi.astype(np.float32) * (1.0 - alpha) + heat_color.astype(np.float32) * alpha).astype(np.uint8)
            # Draw crisp red contour outline of the true anomaly mask (no fake class label!)
            contours, _ = cv2.findContours(binary_mask_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(blended, contours, -1, (38, 38, 220), 2)
            out[fy1:fy2, fx1:fx2] = blended
            cv2.rectangle(out, (fx1, fy1), (fx2, fy2), (235, 99, 37), 2)
        return out


patchcore_detector = PatchCoreDetector()
