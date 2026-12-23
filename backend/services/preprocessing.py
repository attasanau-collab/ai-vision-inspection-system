"""
Image Preprocessing Utilities for Industrial Mobile Vision:
  - Strips black/dark letterbox or pillarbox padding bars (common in mobile screenshots & camera frames)
  - Isolates foreground object cleanly AND renders a Foreground Isolation Debug visualization
    so operators can verify whether any part of the object was accidentally clipped.
"""

from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np


def strip_letterbox_borders(image_bgr: np.ndarray, dark_thresh: int = 16, min_keep_ratio: float = 0.45) -> Tuple[np.ndarray, DictInfo]:
    """
    Detect and trim solid black/near-black letterbox or pillarbox bars from image edges.
    Safely preserves the full image if borders are not uniform black bars.
    """
    h, w = image_bgr.shape[:2]
    if h < 40 or w < 40:
        return image_bgr, {"stripped": False, "crop": [0, 0, w, h]}

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    row_means = np.mean(gray, axis=1)
    row_stds = np.std(gray, axis=1)
    col_means = np.mean(gray, axis=0)
    col_stds = np.std(gray, axis=0)

    is_dark_row = (row_means <= dark_thresh) & (row_stds <= 12.0)
    is_dark_col = (col_means <= dark_thresh) & (col_stds <= 12.0)

    top = 0
    while top < h - 1 and is_dark_row[top]:
        top += 1
    bottom = h
    while bottom > top + 1 and is_dark_row[bottom - 1]:
        bottom -= 1

    left = 0
    while left < w - 1 and is_dark_col[left]:
        left += 1
    right = w
    while right > left + 1 and is_dark_col[right - 1]:
        right -= 1

    new_w, new_h = right - left, bottom - top
    if (top > 0 or bottom < h or left > 0 or right < w) and new_w >= w * min_keep_ratio and new_h >= h * min_keep_ratio:
        return image_bgr[top:bottom, left:right].copy(), {
            "stripped": True,
            "original_size": [w, h],
            "crop": [int(left), int(top), int(right), int(bottom)],
        }

    return image_bgr, {"stripped": False, "original_size": [w, h], "crop": [0, 0, w, h]}


def render_foreground_debug(
    image_bgr: np.ndarray,
    fg_bbox: List[int],
    fg_found: bool,
    used_isolation: bool = True,
) -> np.ndarray:
    """
    Render a clear diagnostic image showing the exact Foreground Isolation boundary:
      - Background outside fg_bbox is darkened so any accidental clipping of the product is immediately obvious
      - Crisp cyan/blue boundary + status banner at top-left
    """
    h, w = image_bgr.shape[:2]
    fx1, fy1, fx2, fy2 = [int(v) for v in fg_bbox]
    fx1, fy1 = max(0, fx1), max(0, fy1)
    fx2, fy2 = min(w - 1, fx2), min(h - 1, fy2)

    debug_img = (image_bgr.astype(np.float32) * 0.35).astype(np.uint8)
    debug_img[fy1:fy2, fx1:fx2] = image_bgr[fy1:fy2, fx1:fx2]

    color = (235, 99, 37) if used_isolation else (100, 116, 139)  # Blue when active
    cv2.rectangle(debug_img, (fx1, fy1), (fx2, fy2), color, max(2, w // 250))

    label = (
        f"FG ISOLATED ({fx2 - fx1}x{fy2 - fy1}px)"
        if (used_isolation and fg_found)
        else "FG FALLBACK CENTER ROI"
        if used_isolation
        else "FULL FRAME (FG ISOLATION OFF)"
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, min(0.85, w / 900.0))
    (tw, th), _ = cv2.getTextSize(label, font, scale, 2)
    cv2.rectangle(debug_img, (8, 8), (8 + tw + 16, 8 + th + 14), color, -1)
    cv2.putText(debug_img, label, (16, 8 + th + 6), font, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return debug_img


DictInfo = dict
