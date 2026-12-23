"""
Metrology & Dimensional Measurement Service.
- Converts pixel measurements to real millimeters ONLY when calibrated (pixels_per_mm > 0)
- Supports 'Defect-Only Mode' (recommended for handheld mobile phone photos where camera distance varies)
- Validates width, height, area, shape, and +/- mm tolerance against Product Standards
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class MeasurementService:
    def measure(
        self,
        opencv_analysis: Dict[str, Any],
        product_standard: Optional[Dict[str, Any]] = None,
        defect_only_mode: bool = True,
        default_pixels_per_mm: float = 0.0,
        default_tolerance_mm: float = 2.0,
    ) -> Dict[str, Any]:
        primary = opencv_analysis.get("primary_object", {})
        width_px = float(primary.get("width_px", 0.0))
        height_px = float(primary.get("height_px", 0.0))
        area_px = float(primary.get("area_px", 0.0))
        circularity = float(primary.get("circularity", 0.0))
        aspect_ratio = float(primary.get("aspect_ratio", 0.0))
        shape_type = str(primary.get("shape_type", "Unknown"))

        std_width = None
        std_height = None
        tolerance_mm = default_tolerance_mm
        pixels_per_mm = default_pixels_per_mm

        if product_standard:
            if product_standard.get("standard_width_mm") is not None:
                std_width = float(product_standard["standard_width_mm"])
            if product_standard.get("standard_height_mm") is not None:
                std_height = float(product_standard["standard_height_mm"])
            if product_standard.get("tolerance_mm") is not None:
                tolerance_mm = float(product_standard["tolerance_mm"])
            if product_standard.get("pixels_per_mm") and float(product_standard["pixels_per_mm"]) > 0:
                pixels_per_mm = float(product_standard["pixels_per_mm"])

        calibrated = pixels_per_mm > 0.0 and not defect_only_mode

        width_mm = None
        height_mm = None
        area_mm2 = None
        width_dev = None
        height_dev = None
        within_tolerance: Optional[bool] = None

        if defect_only_mode:
            summary = (
                "โหมดตรวจจุดเสียเฉพาะตำแหน่ง (Defect-Only Mode): "
                "ไม่นำขนาดพิกเซลมาตัดสินผ่าน/ไม่ผ่าน เนื่องจากระยะถ่ายจากกล้องมือถือไม่คงที่"
            )
        elif not calibrated:
            summary = (
                "ยังไม่ได้ตั้งค่า Calibration (pixels/mm): แสดงเฉพาะค่าพิกเซล "
                "กรุณาตั้งค่า Calibration ในหน้า Settings ก่อนวัดขนาดเป็น mm"
            )
        else:
            width_mm = round(width_px / pixels_per_mm, 2)
            height_mm = round(height_px / pixels_per_mm, 2)
            area_mm2 = round(area_px / (pixels_per_mm * pixels_per_mm), 2)

            checks = []
            if std_width is not None:
                width_dev = round(width_mm - std_width, 2)
                checks.append(abs(width_dev) <= tolerance_mm)
            if std_height is not None:
                height_dev = round(height_mm - std_height, 2)
                checks.append(abs(height_dev) <= tolerance_mm)

            if checks:
                within_tolerance = all(checks)
                if within_tolerance:
                    summary = f"ขนาดอยู่ในเกณฑ์มาตรฐาน ({width_mm} x {height_mm} mm, ±{tolerance_mm} mm)"
                else:
                    summary = f"ขนาดเกินค่าความคลาดเคลื่อน ({width_mm} x {height_mm} mm, เกณฑ์ ±{tolerance_mm} mm)"
            else:
                within_tolerance = None
                summary = f"วัดขนาดได้ {width_mm} x {height_mm} mm (ยังไม่ได้กำหนดขนาดมาตรฐานของชิ้นงาน)"

        return {
            "calibrated": calibrated,
            "defect_only_mode": defect_only_mode,
            "pixels_per_mm": round(pixels_per_mm, 4),
            "width_px": round(width_px, 1),
            "height_px": round(height_px, 1),
            "area_px": round(area_px, 1),
            "width_mm": width_mm,
            "height_mm": height_mm,
            "area_mm2": area_mm2,
            "standard_width_mm": std_width,
            "standard_height_mm": std_height,
            "tolerance_mm": tolerance_mm,
            "width_deviation_mm": width_dev,
            "height_deviation_mm": height_dev,
            "shape_type": shape_type,
            "circularity": circularity,
            "aspect_ratio": aspect_ratio,
            "within_tolerance": within_tolerance,
            "summary": summary,
        }


measurement_service = MeasurementService()
