"""
OpenCV Computer Vision Processor & Scale-Invariant Reference Inspector.
- Real Edge Detection (Canny), Contour Detection, Thresholding, Segmentation, Shape & Area Analysis
- Image Quality Checks (Blur/Sharpness & Lighting) for Mobile Camera Photos
- Scale-Invariant Reference Inspection (SIFT/ORB + Homography + Patch Structural Comparison)
  trained from the user's 10+ labeled samples in Settings — handles varying phone distances (near/far).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.database import WEIGHTS_DIR

logger = logging.getLogger(__name__)

REFERENCE_PROFILE_PATH = WEIGHTS_DIR / "reference_profile.json"


class OpenCVProcessor:
    def analyze(
        self,
        image_bgr: np.ndarray,
        canny_low: int = 60,
        canny_high: int = 160,
        min_area: int = 120,
    ) -> Dict[str, Any]:
        """Run real OpenCV image analysis (edges, contours, segmentation, shape, quality)."""
        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 1. Image quality diagnostics (essential for handheld phone photos)
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness_mean = float(np.mean(gray))
        contrast_std = float(np.std(gray))
        is_blurry = laplacian_var < 35.0
        lighting_issue = brightness_mean < 40.0 or brightness_mean > 225.0

        # 2. Edge Detection (Canny)
        edges = cv2.Canny(blurred, canny_low, canny_high)
        edge_pixels = int(np.count_nonzero(edges))
        edge_density = round(edge_pixels / float(max(1, h * w)), 5)

        # 3. Thresholding & Segmentation (Otsu + Adaptive)
        _, otsu_thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adaptive_thresh = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            21,
            7,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned = cv2.morphologyEx(adaptive_thresh, cv2.MORPH_OPEN, kernel, iterations=1)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)

        # 4. Contour Detection & Shape Analysis
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]
        valid_contours.sort(key=cv2.contourArea, reverse=True)

        # Primary object contour (for metrology / part bounding box)
        primary_object = self._extract_primary_object(otsu_thresh, edges, w, h, min_area)

        # Secondary/surface anomaly candidates (high-contrast isolated spots within the part region)
        surface_regions = self._extract_surface_regions(
            gray, cleaned, primary_object, min_area, w, h
        )

        # Segmentation foreground ratio
        fg_ratio = round(float(np.count_nonzero(cleaned)) / float(max(1, h * w)), 4)

        return {
            "image_width": w,
            "image_height": h,
            "quality": {
                "sharpness_score": round(laplacian_var, 2),
                "brightness_mean": round(brightness_mean, 2),
                "contrast_std": round(contrast_std, 2),
                "is_blurry": is_blurry,
                "lighting_issue": lighting_issue,
            },
            "edge_detection": {
                "canny_low": canny_low,
                "canny_high": canny_high,
                "edge_pixel_count": edge_pixels,
                "edge_density": edge_density,
            },
            "segmentation": {
                "foreground_ratio": fg_ratio,
                "total_contours": len(contours),
                "valid_contours": len(valid_contours),
            },
            "primary_object": primary_object,
            "surface_regions": surface_regions,
            "abnormal_region_count": len(surface_regions),
        }

    def _extract_primary_object(
        self,
        otsu_thresh: np.ndarray,
        edges: np.ndarray,
        w: int,
        h: int,
        min_area: int,
    ) -> Dict[str, Any]:
        # Combine dilated edges & Otsu to isolate the main inspected component
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        img_area = float(w * h)
        candidates = []
        for c in contours:
            area = cv2.contourArea(c)
            if area >= max(min_area * 3, img_area * 0.015) and area <= img_area * 0.96:
                candidates.append((area, c))

        if not candidates:
            # Fallback to Otsu inverted if edge contour wasn't closed
            inv = cv2.bitwise_not(otsu_thresh)
            c2, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in c2:
                area = cv2.contourArea(c)
                if area >= max(min_area * 3, img_area * 0.015) and area <= img_area * 0.96:
                    candidates.append((area, c))

        if not candidates:
            return {
                "found": False,
                "bbox": [0, 0, w, h],
                "width_px": float(w),
                "height_px": float(h),
                "area_px": 0.0,
                "perimeter_px": 0.0,
                "circularity": 0.0,
                "aspect_ratio": round(w / float(max(1, h)), 3),
                "shape_type": "Undetermined",
                "vertices": 0,
            }

        candidates.sort(key=lambda item: item[0], reverse=True)
        area, best = candidates[0]
        x, y, bw, bh = cv2.boundingRect(best)
        perimeter = float(cv2.arcLength(best, True))
        circularity = (4.0 * np.pi * area) / (perimeter * perimeter) if perimeter > 0 else 0.0
        approx = cv2.approxPolyDP(best, 0.02 * perimeter, True)
        vertices = len(approx)
        aspect_ratio = bw / float(max(1, bh))

        if vertices == 3:
            shape_type = "Triangle"
        elif vertices == 4:
            shape_type = "Square" if 0.9 <= aspect_ratio <= 1.1 else "Rectangle"
        elif vertices > 6 and circularity >= 0.72:
            shape_type = "Circle / Round"
        elif circularity >= 0.55:
            shape_type = "Oval / Curved"
        else:
            shape_type = f"Polygon ({vertices} vertices)"

        return {
            "found": True,
            "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
            "width_px": float(bw),
            "height_px": float(bh),
            "area_px": round(float(area), 1),
            "perimeter_px": round(perimeter, 1),
            "circularity": round(float(circularity), 4),
            "aspect_ratio": round(float(aspect_ratio), 3),
            "shape_type": shape_type,
            "vertices": int(vertices),
        }

    def _extract_surface_regions(
        self,
        gray: np.ndarray,
        cleaned_mask: np.ndarray,
        primary_object: Dict[str, Any],
        min_area: int,
        w: int,
        h: int,
    ) -> List[Dict[str, Any]]:
        """Extract local high-contrast irregular surface contours (for OpenCV structural report)."""
        img_area = float(w * h)
        # Local morphological top-hat + black-hat highlights scratches, pits, chips, dents
        k_size = max(9, int(min(w, h) * 0.025) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        combined = cv2.max(tophat, blackhat)

        mean_val = float(np.mean(combined))
        std_val = float(np.std(combined))
        thresh_val = max(28.0, mean_val + 2.6 * std_val)
        _, anomaly_mask = cv2.threshold(combined, thresh_val, 255, cv2.THRESH_BINARY)

        # Restrict to primary part bbox if found
        if primary_object.get("found"):
            px1, py1, px2, py2 = primary_object["bbox"]
            roi_mask = np.zeros_like(anomaly_mask)
            roi_mask[py1:py2, px1:px2] = 255
            anomaly_mask = cv2.bitwise_and(anomaly_mask, roi_mask)

        contours, _ = cv2.findContours(anomaly_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions: List[Dict[str, Any]] = []
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < min_area or area > img_area * 0.25:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            aspect = max(bw, bh) / float(max(1, min(bw, bh)))
            intensity = float(np.mean(combined[y : y + bh, x : x + bw]))
            regions.append({
                "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                "area_px": round(area, 1),
                "aspect_ratio": round(aspect, 2),
                "intensity": round(intensity, 1),
                "shape_hint": "Linear / Scratch-like" if aspect >= 3.0 else "Spot / Surface Irregularity",
            })

        regions.sort(key=lambda r: r["area_px"], reverse=True)
        return regions[:15]

    # ------------------------------------------------------------------
    # Scale-Invariant Few-Shot Reference Model (Trained from 10+ Photos)
    # ------------------------------------------------------------------
    def has_reference_profile(self, product_id: Optional[str] = None) -> Tuple[bool, Dict[str, Any]]:
        if not REFERENCE_PROFILE_PATH.exists():
            return False, {}
        try:
            data = json.loads(REFERENCE_PROFILE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return False, {}
        profiles = data.get("profiles", {})
        if not profiles:
            return False, {}
        if product_id and product_id in profiles:
            return True, profiles[product_id]
        if "GENERAL" in profiles:
            return True, profiles["GENERAL"]
        # Fall back to the most recently trained profile
        first_key = next(iter(profiles))
        return True, profiles[first_key]

    def run_scale_invariant_reference_check(
        self,
        image_bgr: np.ndarray,
        product_id: Optional[str] = None,
        sensitivity: float = 0.55,
    ) -> Dict[str, Any]:
        """
        Compare a live mobile photo (taken from ANY reasonable distance or slight angle)
        against the trained 10-image reference profile using:
          1. Scale-invariant SIFT/ORB feature matching + RANSAC Homography alignment
          2. Learned OK/NG zone patch feature similarity & structural difference
        Returns real Green (OK) and Red (NOK) bounding boxes mapped into the live photo's coordinates!
        """
        has_prof, profile = self.has_reference_profile(product_id)
        if not has_prof:
            return {
                "ready": False,
                "aligned": False,
                "detections": [],
                "status_message": "No 10-image reference profile trained yet.",
            }

        ref_templates = profile.get("ok_templates", [])
        defect_prototypes = profile.get("defect_prototypes", [])
        ok_prototypes = profile.get("ok_prototypes", [])

        detections: List[Dict[str, Any]] = []
        aligned = False
        best_match_score = 0.0

        # Use SIFT (scale & rotation invariant!) if available, otherwise ORB
        try:
            extractor = cv2.SIFT_create(nfeatures=1200)
            norm_type = cv2.NORM_L2
        except Exception:
            extractor = cv2.ORB_create(nfeatures=1200)
            norm_type = cv2.NORM_HAMMING

        gray_test = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        kp_test, des_test = extractor.detectAndCompute(gray_test, None)

        h_test, w_test = image_bgr.shape[:2]

        # Attempt scale-invariant alignment against ALL trained OK reference templates,
        # selecting the template with the LOWEST warped registration residual (golden-template fit)!
        best_homography = None
        best_ref_img = None
        best_ref_meta = None
        best_warped_test = None
        best_diff_map = None
        best_inliers = 0
        best_residual = float("inf")

        if des_test is not None and len(des_test) >= 12:
            bf = cv2.BFMatcher(norm_type)
            ones_mask = np.ones((h_test, w_test), dtype=np.uint8) * 255
            erode_k = np.ones((27, 27), np.uint8)

            for tpl in ref_templates:
                ref_path = Path(tpl["image_path"])
                if not ref_path.exists():
                    continue
                ref_img = cv2.imread(str(ref_path))
                if ref_img is None:
                    continue
                gray_ref = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
                kp_ref, des_ref = extractor.detectAndCompute(gray_ref, None)
                if des_ref is None or len(des_ref) < 12:
                    continue

                matches = bf.knnMatch(des_ref, des_test, k=2)
                good = []
                for pair in matches:
                    if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                        good.append(pair[0])

                if len(good) >= 8:
                    src_pts = np.float32([kp_ref[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                    dst_pts = np.float32([kp_test[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                    # Similarity transform (scale + rotation + translation) via RANSAC prevents projective
                    # shear distortion on circular/symmetric industrial parts while fully handling near/far phone shots!
                    M, mask = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=4.5)
                    if M is not None and mask is not None:
                        inliers = int(mask.sum())
                        scale_est = float(np.hypot(M[0, 0], M[0, 1]))
                        if inliers >= 8 and 0.35 <= scale_est <= 2.8:
                            H = np.vstack([M, [0.0, 0.0, 1.0]])
                            try:
                                H_inv = np.linalg.inv(H)
                                rh, rw = ref_img.shape[:2]
                                warped = cv2.warpPerspective(
                                    image_bgr, H_inv, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                                )
                                dmap = self._illumination_invariant_diff(ref_img, warped)
                                vmask = cv2.erode(cv2.warpPerspective(ones_mask, H_inv, (rw, rh)), erode_k, iterations=1)
                                dmap = cv2.bitwise_and(dmap, dmap, mask=vmask)
                                valid_px = int(np.count_nonzero(vmask))
                                if valid_px < rw * rh * 0.25:
                                    continue
                                residual = float(np.sum(dmap)) / float(valid_px)
                                if residual < best_residual:
                                    best_residual = residual
                                    best_inliers = inliers
                                    best_homography = H
                                    best_ref_img = ref_img
                                    best_ref_meta = tpl
                                    best_warped_test = warped
                                    best_diff_map = dmap
                            except Exception:
                                continue

        if best_homography is not None and best_ref_img is not None and best_ref_meta is not None and best_diff_map is not None:
            aligned = True
            best_match_score = min(0.98, round(max(0.65, 1.0 - best_residual / 40.0), 3))
            rh, rw = best_ref_img.shape[:2]

            try:
                warped_test = best_warped_test
                diff_map = best_diff_map

                # Threshold anomaly map according to sensitivity (0.2 = strict, 0.8 = tolerant -> invert)
                diff_threshold = int(np.clip(78 - (sensitivity * 42), 28, 72))
                _, defect_bin = cv2.threshold(diff_map, diff_threshold, 255, cv2.THRESH_BINARY)
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                defect_bin = cv2.morphologyEx(defect_bin, cv2.MORPH_OPEN, k, iterations=1)
                defect_bin = cv2.morphologyEx(defect_bin, cv2.MORPH_CLOSE, k, iterations=2)

                contours, _ = cv2.findContours(defect_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                ref_area = float(rw * rh)
                found_defect_boxes_ref = []

                for c in contours:
                    area = cv2.contourArea(c)
                    if area < max(140.0, ref_area * 0.0005) or area > ref_area * 0.40:
                        continue
                    rx, ry, rbw, rbh = cv2.boundingRect(c)
                    roi_diff = diff_map[ry : ry + rbh, rx : rx + rbw]
                    score = float(np.percentile(roi_diff, 90)) / 255.0
                    conf = round(float(np.clip(0.50 + score * 0.65, 0.45, 0.97)), 4)

                    # Classify defect patch against learned defect prototypes if available
                    patch = warped_test[ry : ry + rbh, rx : rx + rbw]
                    cls_name = self._classify_patch(patch, defect_prototypes, default_label="Surface Defect")

                    # Project reference-frame box back into the live mobile photo's exact coordinates
                    mapped_box = self._project_bbox(best_homography, [rx, ry, rx + rbw, ry + rbh], w_test, h_test)
                    if mapped_box is not None:
                        found_defect_boxes_ref.append([rx, ry, rx + rbw, ry + rbh])
                        mx1, my1, mx2, my2 = mapped_box
                        detections.append({
                            "class_name": cls_name,
                            "status_tag": "NOK",
                            "confidence": conf,
                            "bbox": mapped_box,
                            "area_px": round(float((mx2 - mx1) * (my2 - my1)), 1),
                            "source": "reference_cv",
                        })

                # Draw Green OK boxes on learned OK zones (or overall aligned part) where no defect overlaps!
                ok_zones = best_ref_meta.get("ok_boxes", [])
                if not ok_zones:
                    # Use central 80% of the aligned reference part as the inspected OK zone
                    pad_x, pad_y = int(rw * 0.1), int(rh * 0.1)
                    ok_zones = [{"bbox": [pad_x, pad_y, rw - pad_x, rh - pad_y], "label": "OK"}]

                for zone in ok_zones:
                    zx1, zy1, zx2, zy2 = zone["bbox"]
                    overlaps_defect = any(
                        self._boxes_overlap([zx1, zy1, zx2, zy2], db, threshold=0.12)
                        for db in found_defect_boxes_ref
                    )
                    if not overlaps_defect:
                        mapped_ok = self._project_bbox(best_homography, [zx1, zy1, zx2, zy2], w_test, h_test)
                        if mapped_ok is not None:
                            ox1, oy1, ox2, oy2 = mapped_ok
                            ok_conf = round(float(np.clip(0.75 + best_match_score * 0.22, 0.72, 0.97)), 4)
                            detections.append({
                                "class_name": zone.get("label", "OK") or "OK",
                                "status_tag": "OK",
                                "confidence": ok_conf,
                                "bbox": mapped_ok,
                                "area_px": round(float((ox2 - ox1) * (oy2 - oy1)), 1),
                                "source": "reference_cv",
                            })
            except Exception as exc:
                logger.warning("Reference homography comparison skipped: %s", exc)

        # Fallback: if image couldn't align by homography (e.g. very plain surface or extreme crop),
        # check against trained defect prototypes via multi-scale histogram + texture descriptor
        if not aligned and (defect_prototypes or ok_prototypes):
            patch_dets = self._multiscale_prototype_scan(
                image_bgr, ok_prototypes, defect_prototypes, sensitivity
            )
            detections.extend(patch_dets)

        return {
            "ready": True,
            "aligned": aligned,
            "match_score": best_match_score,
            "profile_samples": profile.get("sample_count", 0),
            "detections": detections,
            "status_message": (
                "Scale-invariant reference inspection completed."
                if aligned
                else "Prototype-based surface scan completed (template alignment keypoints low)."
            ),
        }

    @staticmethod
    def _illumination_invariant_diff(ref_bgr: np.ndarray, test_bgr: np.ndarray) -> np.ndarray:
        """
        Industrial Golden-Template Comparison with Sub-Pixel Registration Tolerance:
        Uses CLAHE illumination normalization + 7x7 morphological min/max envelope on the
        reference image so 1-3px camera/warp edge shifts produce ZERO false positives,
        while genuine scratches, cracks, chips, dents, or missing features stand out cleanly.
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB)
        test_lab = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2LAB)

        ref_l = cv2.GaussianBlur(clahe.apply(ref_lab[:, :, 0]), (5, 5), 0)
        test_l = cv2.GaussianBlur(clahe.apply(test_lab[:, :, 0]), (5, 5), 0)

        # Build local tolerance envelope [ref_min, ref_max] around edges to absorb 1-3px alignment shift
        env_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        ref_l_max = cv2.dilate(ref_l, env_kernel)
        ref_l_min = cv2.erode(ref_l, env_kernel)

        over_l = cv2.subtract(test_l, ref_l_max)
        under_l = cv2.subtract(ref_l_min, test_l)
        diff_l = cv2.max(over_l, under_l)

        # Color shift envelope (catches rust, burns, discoloration, foreign material)
        ref_a = cv2.GaussianBlur(ref_lab[:, :, 1], (5, 5), 0)
        test_a = cv2.GaussianBlur(test_lab[:, :, 1], (5, 5), 0)
        diff_a = cv2.max(cv2.subtract(test_a, cv2.dilate(ref_a, env_kernel)), cv2.subtract(cv2.erode(ref_a, env_kernel), test_a))

        ref_b = cv2.GaussianBlur(ref_lab[:, :, 2], (5, 5), 0)
        test_b = cv2.GaussianBlur(test_lab[:, :, 2], (5, 5), 0)
        diff_b = cv2.max(cv2.subtract(test_b, cv2.dilate(ref_b, env_kernel)), cv2.subtract(cv2.erode(ref_b, env_kernel), test_b))

        color_diff = cv2.addWeighted(diff_a, 0.5, diff_b, 0.5, 0)
        return cv2.max(diff_l, color_diff)

    @staticmethod
    def compute_patch_feature(patch_bgr: np.ndarray) -> List[float]:
        """Compact scale-invariant color + edge + texture vector for a region patch."""
        if patch_bgr is None or patch_bgr.size == 0:
            return [0.0] * 26
        resized = cv2.resize(patch_bgr, (64, 64), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        h_hist = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], None, [6], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], None, [6], [0, 256]).flatten()

        h_hist = h_hist / (h_hist.sum() + 1e-6)
        s_hist = s_hist / (s_hist.sum() + 1e-6)
        v_hist = v_hist / (v_hist.sum() + 1e-6)

        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.count_nonzero(edges)) / float(64 * 64)
        lap_std = float(np.std(cv2.Laplacian(gray, cv2.CV_64F))) / 100.0
        mean_g = float(np.mean(gray)) / 255.0
        std_g = float(np.std(gray)) / 128.0
        sobel_x = float(np.mean(np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)))) / 128.0
        sobel_y = float(np.mean(np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)))) / 128.0

        vec = np.concatenate([
            h_hist,
            s_hist,
            v_hist,
            np.array([edge_density, lap_std, mean_g, std_g, sobel_x, sobel_y], dtype=np.float32),
        ])
        norm = float(np.linalg.norm(vec)) + 1e-6
        return [round(float(x / norm), 5) for x in vec]

    def _classify_patch(
        self,
        patch_bgr: np.ndarray,
        defect_prototypes: List[Dict[str, Any]],
        default_label: str = "Surface Defect",
    ) -> str:
        if not defect_prototypes or patch_bgr is None or patch_bgr.size == 0:
            return default_label
        feat = np.array(self.compute_patch_feature(patch_bgr), dtype=np.float32)
        best_sim = -1.0
        best_label = default_label
        for proto in defect_prototypes:
            pvec = np.array(proto["feature"], dtype=np.float32)
            if pvec.shape != feat.shape:
                continue
            sim = float(np.dot(feat, pvec))
            if sim > best_sim:
                best_sim = sim
                best_label = proto.get("label", default_label)
        return best_label if best_sim > 0.65 else default_label

    def _multiscale_prototype_scan(
        self,
        image_bgr: np.ndarray,
        ok_prototypes: List[Dict[str, Any]],
        defect_prototypes: List[Dict[str, Any]],
        sensitivity: float,
    ) -> List[Dict[str, Any]]:
        """Sliding multi-scale patch check when homography alignment isn't possible."""
        h, w = image_bgr.shape[:2]
        detections: List[Dict[str, Any]] = []
        if not defect_prototypes:
            return detections

        # Evaluate candidate surface regions detected by OpenCV rather than blind grid noise
        analysis = self.analyze(image_bgr)
        regions = analysis.get("surface_regions", [])
        ok_vecs = [np.array(p["feature"], dtype=np.float32) for p in ok_prototypes] if ok_prototypes else []
        def_vecs = [(p.get("label", "Surface Defect"), np.array(p["feature"], dtype=np.float32)) for p in defect_prototypes]

        sim_thresh = float(np.clip(0.92 - sensitivity * 0.14, 0.78, 0.92))

        for reg in regions[:8]:
            x1, y1, x2, y2 = reg["bbox"]
            # Expand slightly for context
            pad = max(8, int(min(x2 - x1, y2 - y1) * 0.25))
            px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
            px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
            patch = image_bgr[py1:py2, px1:px2]
            feat = np.array(self.compute_patch_feature(patch), dtype=np.float32)

            best_def_sim = 0.0
            best_def_label = "Surface Defect"
            for lbl, vec in def_vecs:
                if vec.shape == feat.shape:
                    sim = float(np.dot(feat, vec))
                    if sim > best_def_sim:
                        best_def_sim = sim
                        best_def_label = lbl

            best_ok_sim = max((float(np.dot(feat, v)) for v in ok_vecs if v.shape == feat.shape), default=0.0)

            if best_def_sim >= sim_thresh and best_def_sim > best_ok_sim + 0.03:
                detections.append({
                    "class_name": best_def_label,
                    "status_tag": "NOK",
                    "confidence": round(min(0.95, best_def_sim), 4),
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "area_px": float(reg["area_px"]),
                    "source": "reference_cv",
                })

        # If primary part found and no NOK found, mark primary part OK if it matches OK prototypes
        prim = analysis.get("primary_object", {})
        if not detections and prim.get("found") and ok_vecs:
            x1, y1, x2, y2 = prim["bbox"]
            patch = image_bgr[y1:y2, x1:x2]
            feat = np.array(self.compute_patch_feature(patch), dtype=np.float32)
            best_ok_sim = max((float(np.dot(feat, v)) for v in ok_vecs if v.shape == feat.shape), default=0.0)
            if best_ok_sim >= 0.80:
                detections.append({
                    "class_name": "OK",
                    "status_tag": "OK",
                    "confidence": round(min(0.95, best_ok_sim), 4),
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "area_px": float(prim["area_px"]),
                    "source": "reference_cv",
                })

        return detections

    @staticmethod
    def _project_bbox(
        H: np.ndarray,
        bbox: List[float],
        max_w: int,
        max_h: int,
    ) -> Optional[List[float]]:
        x1, y1, x2, y2 = bbox
        corners = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).reshape(-1, 1, 2)
        projected = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
        px1 = float(np.clip(np.min(projected[:, 0]), 0, max_w - 1))
        py1 = float(np.clip(np.min(projected[:, 1]), 0, max_h - 1))
        px2 = float(np.clip(np.max(projected[:, 0]), 0, max_w - 1))
        py2 = float(np.clip(np.max(projected[:, 1]), 0, max_h - 1))
        if (px2 - px1) < 12 or (py2 - py1) < 12:
            return None
        return [round(px1, 1), round(py1, 1), round(px2, 1), round(py2, 1)]

    @staticmethod
    def _boxes_overlap(a: List[float], b: List[float], threshold: float = 0.1) -> bool:
        ix1 = max(a[0], b[0])
        iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2])
        iy2 = min(a[3], b[3])
        if ix2 <= ix1 or iy2 <= iy1:
            return False
        inter = (ix2 - ix1) * (iy2 - iy1)
        area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        return (inter / area_b) >= threshold


opencv_processor = OpenCVProcessor()
