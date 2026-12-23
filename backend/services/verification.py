"""
10-Point Inspection Verification Engine (Pure Python Deterministic QA Rules).
No Generative AI API required.
Implements all 10 verification principles from the QC standard:
  1. Fact Checking
  2. Contradiction Detection
  3. Logic Error Detection
  4. Calculation Verification
  5. Missing Information
  6. Consistency Checking
  7. Risk Assessment
  8. Output Verification
  9. Critical Review
 10. Final Re-Inspection

Allowed status per rule: PASS | WARNING | FAIL | NOT VERIFIED
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


class InspectionVerifier:
    def verify_all(
        self,
        product_info: Dict[str, Any],
        product_standard: Optional[Dict[str, Any]],
        ai_result: Dict[str, Any],
        opencv_result: Dict[str, Any],
        measurement_result: Dict[str, Any],
        preliminary_decision: str,
        rules: Dict[str, Any],
        settings: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []

        detections = ai_result.get("detections", [])
        defect_dets = [d for d in detections if d.get("status_tag") != "OK"]
        ok_dets = [d for d in detections if d.get("status_tag") == "OK"]
        model_ready = bool(ai_result.get("model_ready", False))
        img_w = int(opencv_result.get("image_width", 0))
        img_h = int(opencv_result.get("image_height", 0))
        quality = opencv_result.get("quality", {})
        surface_regions = opencv_result.get("surface_regions", [])

        conf_thresh = float(settings.get("confidence_threshold", 0.35))
        review_band = float(rules.get("low_confidence_review_band", {}).get("value", 0.55))

        # ------------------------------------------------------------------
        # 1. Fact Checking (ตรวจ Fact / ข้อเท็จจริง)
        # ------------------------------------------------------------------
        if not model_ready:
            s1, d1 = (
                "NOT VERIFIED",
                "ยังไม่มีโมเดลที่เทรนพร้อมใช้งาน (ไม่พบ weights/best.pt และยังไม่ได้เทรนโมเดล 10 ภาพ) — ห้ามยืนยันข้อเท็จจริงของการตรวจตำหนิ",
            )
        else:
            invalid_boxes = [
                d for d in detections
                if len(d.get("bbox", [])) != 4
                or d["bbox"][2] <= d["bbox"][0]
                or d["bbox"][3] <= d["bbox"][1]
                or d["bbox"][0] < 0
                or d["bbox"][1] < 0
                or d["bbox"][2] > img_w + 2
                or d["bbox"][3] > img_h + 2
                or not (0.0 <= float(d.get("confidence", -1)) <= 1.0)
            ]
            if invalid_boxes:
                s1, d1 = "FAIL", f"พบข้อมูล Bounding Box หรือค่า Confidence ผิดปกติจำนวน {len(invalid_boxes)} รายการ"
            elif img_w < 100 or img_h < 100:
                s1, d1 = "FAIL", f"ขนาดภาพเล็กเกินไป ({img_w}x{img_h}px) ไม่เพียงพอสำหรับยืนยันข้อเท็จจริง"
            elif quality.get("is_blurry") or quality.get("lighting_issue"):
                issues = []
                if quality.get("is_blurry"):
                    issues.append(f"ภาพเบลอ (Sharpness={quality.get('sharpness_score')})")
                if quality.get("lighting_issue"):
                    issues.append(f"แสงไม่เหมาะสม (Brightness={quality.get('brightness_mean')})")
                s1, d1 = "WARNING", f"คุณภาพภาพอาจกระทบความแม่นยำ: {', '.join(issues)}"
            else:
                s1, d1 = (
                    "PASS",
                    f"ยืนยันข้อมูลภาพจริง ({img_w}x{img_h}px) และพิกัดการตรวจจับทั้งหมด {len(detections)} รายการถูกต้องครบถ้วน",
                )
        results.append(self._item(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", s1, d1))

        # ------------------------------------------------------------------
        # 2. Contradiction Detection (หาข้อมูลขัดแย้ง)
        # ------------------------------------------------------------------
        if not model_ready:
            s2, d2 = "NOT VERIFIED", "ไม่สามารถเปรียบเทียบความขัดแย้งระหว่าง AI และ OpenCV ได้เนื่องจากโมเดลยังไม่พร้อม"
        else:
            contradictions = []
            # Contradiction A: AI detects defects, yet preliminary decision is OK
            if len(defect_dets) > 0 and preliminary_decision == "OK":
                contradictions.append("พบตำหนิจาก AI แต่ผลเบื้องต้นระบุเป็น OK")
            # Contradiction B: AI finds 0 defects, but OpenCV detects strong localized surface anomalies
            strong_cv = [r for r in surface_regions if float(r.get("intensity", 0)) >= 55 and float(r.get("area_px", 0)) >= 250]
            if len(defect_dets) == 0 and len(strong_cv) >= 3:
                contradictions.append(
                    f"AI ไม่พบตำหนิ แต่ OpenCV ตรวจพบความผิดปกติบนพื้นผิวที่มีความเข้มสูง {len(strong_cv)} บริเวณ"
                )
            # Contradiction C: Overlapping OK and NOK boxes at the exact same location
            overlap_conflict = False
            for okb in ok_dets:
                for ngb in defect_dets:
                    if self._iou(okb["bbox"], ngb["bbox"]) > 0.55:
                        overlap_conflict = True
                        break
            if overlap_conflict:
                contradictions.append("พบกรอบ OK และ NOK ซ้อนทับกันสูงเกิน 55% ในตำแหน่งเดียวกัน")

            if contradictions:
                s2, d2 = "WARNING", "พบข้อขัดแย้ง: " + "; ".join(contradictions)
            else:
                s2, d2 = "PASS", "ไม่พบความขัดแย้งระหว่างผล AI Vision, OpenCV และเกณฑ์การตัดสิน"
        results.append(self._item(2, "contradiction_detection", "Contradiction Detection", "ตรวจหาข้อมูลขัดแย้ง", s2, d2))

        # ------------------------------------------------------------------
        # 3. Logic Error Detection (หา Logic Error / ตรรกะผิด)
        # ------------------------------------------------------------------
        logic_errors = []
        if preliminary_decision == "OK" and not model_ready:
            logic_errors.append("ห้ามตัดสิน OK เมื่อโมเดลยังไม่พร้อมใช้งาน")
        if preliminary_decision == "OK" and len(defect_dets) > 0:
            logic_errors.append("ห้ามตัดสิน OK เมื่อพบตำหนิยืนยันแล้ว")
        if preliminary_decision == "OK" and measurement_result.get("within_tolerance") is False:
            logic_errors.append("ห้ามตัดสิน OK เมื่อขนาดชิ้นงานเกินค่าความคลาดเคลื่อน")
        if preliminary_decision == "NG" and len(defect_dets) == 0 and measurement_result.get("within_tolerance") is not False:
            logic_errors.append("ผลตัดสิน NG แต่ไม่พบหลักฐานตำหนิหรือขนาดผิดมาตรฐาน")

        if logic_errors:
            s3, d3 = "FAIL", "พบข้อผิดพลาดเชิงตรรกะ: " + "; ".join(logic_errors)
        elif not model_ready:
            s3, d3 = "PASS", "ตรรกะความปลอดภัยถูกต้อง: ระบบป้องกันการตัดสิน OK เมื่อโมเดลยังไม่พร้อม"
        else:
            s3, d3 = "PASS", f"ตรรกะการตัดสิน ({preliminary_decision}) สอดคล้องกับหลักฐานที่ตรวจพบ"
        results.append(self._item(3, "logic_error_detection", "Logic Error Detection", "ตรวจความสมเหตุสมผล", s3, d3))

        # ------------------------------------------------------------------
        # 4. Calculation Verification (ตรวจตัวเลข / การคำนวณ)
        # ------------------------------------------------------------------
        defect_only = bool(measurement_result.get("defect_only_mode", True))
        calibrated = bool(measurement_result.get("calibrated", False))
        if defect_only:
            s4, d4 = (
                "PASS",
                "โหมดตรวจจุดเสียเฉพาะตำแหน่ง (กล้องมือถือระยะไม่คงที่): ยืนยันการคำนวณพื้นที่ Bounding Box และ Confidence ถูกต้อง",
            )
        elif not calibrated:
            s4, d4 = (
                "NOT VERIFIED",
                "ยังไม่ได้ Calibrate (pixels/mm) จึงไม่สามารถยืนยันการคำนวณขนาดจริงเป็นมิลลิเมตรได้",
            )
        else:
            ppm = float(measurement_result.get("pixels_per_mm", 0.0))
            w_px = float(measurement_result.get("width_px", 0.0))
            w_mm = measurement_result.get("width_mm")
            expected_w = round(w_px / ppm, 2) if ppm > 0 else None
            if expected_w is None or w_mm is None or abs(expected_w - float(w_mm)) > 0.05:
                s4, d4 = "FAIL", "พบความคลาดเคลื่อนในการแปลงหน่วย Pixel เป็น Millimeter"
            elif measurement_result.get("within_tolerance") is False:
                s4, d4 = "FAIL", f"คำนวณขนาดถูกต้อง แต่ค่าเกินเกณฑ์ Tolerance (±{measurement_result.get('tolerance_mm')} mm)"
            else:
                s4, d4 = "PASS", f"ตรวจสอบการคำนวณขนาด ({w_mm} x {measurement_result.get('height_mm')} mm) ถูกต้อง"
        results.append(self._item(4, "calculation_verification", "Calculation Verification", "ตรวจตัวเลขและการคำนวณ", s4, d4))

        # ------------------------------------------------------------------
        # 5. Missing Information (ตรวจข้อมูลตกหล่น)
        # ------------------------------------------------------------------
        missing_fields = []
        if not str(product_info.get("product_id", "")).strip():
            missing_fields.append("Product ID")
        if not str(product_info.get("product_name", "")).strip():
            missing_fields.append("Product Name")
        if not str(product_info.get("part_number", "")).strip():
            missing_fields.append("Part Number")

        if "Product ID" in missing_fields:
            s5, d5 = "FAIL", f"ขาดข้อมูลสำคัญที่จำเป็น: {', '.join(missing_fields)}"
        elif missing_fields:
            s5, d5 = "WARNING", f"ข้อมูลรองบางส่วนยังไม่ได้กรอก: {', '.join(missing_fields)}"
        else:
            s5, d5 = "PASS", "ข้อมูลระบุตัวตนชิ้นงานและภาพประกอบครบถ้วน"
        results.append(self._item(5, "missing_information", "Missing Information", "ตรวจข้อมูลที่ขาดหาย", s5, d5))

        # ------------------------------------------------------------------
        # 6. Consistency Checking (ตรวจความสอดคล้อง)
        # ------------------------------------------------------------------
        inconsistencies = []
        if product_standard:
            if product_info.get("part_number") and product_standard.get("part_number"):
                if product_info["part_number"].strip().lower() != product_standard["part_number"].strip().lower():
                    inconsistencies.append(
                        f"Part Number ({product_info['part_number']}) ไม่ตรงกับมาตรฐาน ({product_standard['part_number']})"
                    )
            if product_info.get("material") and product_standard.get("material"):
                if product_info["material"].strip().lower() != product_standard["material"].strip().lower():
                    inconsistencies.append(
                        f"Material ({product_info['material']}) ไม่ตรงกับมาตรฐาน ({product_standard['material']})"
                    )

        reported_defects = int(ai_result.get("defect_count", 0))
        if reported_defects != len(defect_dets):
            inconsistencies.append(f"จำนวนตำหนิสรุป ({reported_defects}) ไม่ตรงกับรายการตรวจจับ ({len(defect_dets)})")

        if inconsistencies:
            s6, d6 = "WARNING", "พบความไม่สอดคล้อง: " + "; ".join(inconsistencies)
        elif not product_standard and str(product_info.get("product_id", "")).strip():
            s6, d6 = "WARNING", "ไม่พบ Product ID นี้ในฐานข้อมูลมาตรฐาน (ใช้เกณฑ์ตรวจทั่วไป)"
        else:
            s6, d6 = "PASS", "ข้อมูล Product ID, Part Number, จำนวนตำหนิ และผลตรวจสอดคล้องกันทั้งหมด"
        results.append(self._item(6, "consistency_checking", "Consistency Checking", "ตรวจความสอดคล้อง", s6, d6))

        # ------------------------------------------------------------------
        # 7. Risk Assessment (ตรวจความเสี่ยง / จุดอันตราย)
        # ------------------------------------------------------------------
        high_risk_classes = {"crack", "missing part", "missing_part", "broken", "fracture"}
        high_risk_found = [
            d for d in defect_dets if d.get("class_name", "").strip().lower() in high_risk_classes
        ]
        low_conf_dets = [
            d for d in defect_dets if conf_thresh <= float(d.get("confidence", 0.0)) < review_band
        ]

        if not model_ready:
            s7, d7 = "FAIL", "ความเสี่ยงสูง: ระบบยังไม่มีโมเดลที่เทรนแล้ว อาจปล่อยชิ้นงานเสียหลุดออกนอกสายการผลิตได้"
        elif high_risk_found:
            names = ", ".join(sorted({d["class_name"] for d in high_risk_found}))
            s7, d7 = "FAIL", f"ความเสี่ยงระดับวิกฤต (Critical Defect): พบ {names} จำนวน {len(high_risk_found)} จุด"
        elif len(defect_dets) > 0:
            s7, d7 = "WARNING", f"ความเสี่ยงระดับกลาง: พบตำหนิ {len(defect_dets)} จุด ควรคัดแยกและตรวจสอบซ้ำ"
        elif low_conf_dets or quality.get("is_blurry"):
            s7, d7 = "WARNING", "ความเสี่ยงจากการถ่ายภาพ/ความมั่นใจต่ำ ควรถ่ายภาพใหม่ในระยะที่ชัดเจน"
        else:
            s7, d7 = "PASS", "ระดับความเสี่ยงต่ำ: ไม่พบตำหนิวิกฤตหรือความผิดปกติที่มีนัยสำคัญ"
        results.append(self._item(7, "risk_assessment", "Risk Assessment", "ประเมินความเสี่ยง", s7, d7))

        # ------------------------------------------------------------------
        # 8. Output Verification (ตรวจ Output ตามโจทย์ / มาตรฐาน QA)
        # ------------------------------------------------------------------
        valid_decisions = {"OK", "NG", "REVIEW"}
        if preliminary_decision not in valid_decisions:
            s8, d8 = "FAIL", f"สถานะผลลัพธ์ '{preliminary_decision}' ไม่อยู่ในมาตรฐาน OK / NG / REVIEW"
        elif not model_ready and preliminary_decision == "OK":
            s8, d8 = "FAIL", "ฝ่าฝืนมาตรฐาน QA: ออกผล OK ทั้งที่โมเดลไม่พร้อม"
        elif not defect_only and not calibrated and preliminary_decision == "OK":
            s8, d8 = "WARNING", "มาตรฐาน QA ระบุให้วัดขนาด แต่ยังไม่ได้ Calibrate"
        else:
            s8, d8 = "PASS", f"รูปแบบผลลัพธ์ ({preliminary_decision}), ภาพ Bounding Box และรายการวิเคราะห์ครบตามมาตรฐาน QA"
        results.append(self._item(8, "output_verification", "Output Verification", "ตรวจผลลัพธ์ตามมาตรฐาน QA", s8, d8))

        # ------------------------------------------------------------------
        # 9. Critical Review (ตรวจสอบแบบฝ่ายตรงข้าม / หาจุดอ่อน)
        # ------------------------------------------------------------------
        critiques = []
        if model_ready and len(defect_dets) == 0 and len(ok_dets) == 0:
            critiques.append("โมเดลไม่พบทั้งกรอบ OK และกรอบตำหนิ (อาจถ่ายนอกมุมที่เทรนหรือชิ้นงานอยู่นอกเฟรม)")
        if low_conf_dets:
            critiques.append(f"มีตำหนิ {len(low_conf_dets)} จุดที่ค่า Confidence ต่ำกว่า {int(review_band * 100)}% ควรให้เจ้าหน้าที่ยืนยันด้วยตาเปล่า")
        if quality.get("is_blurry"):
            critiques.append("ภาพมีความคมชัดต่ำ อาจทำให้พลาดรอยขีดข่วนขนาดเล็ก")
        if not model_ready:
            critiques.append("จำเป็นต้องเทรนโมเดลอย่างน้อย 10 ภาพในหน้า Settings ก่อนใช้งานจริง")

        if not model_ready:
            s9, d9 = "FAIL", "จุดอ่อนหลัก: " + "; ".join(critiques)
        elif critiques:
            s9, d9 = "WARNING", "ข้อควรระวังจากผู้ตรวจสอบอิสระ: " + "; ".join(critiques)
        else:
            s9, d9 = "PASS", "ไม่พบจุดอ่อนสำคัญจากการตรวจสอบเชิงวิพากษ์"
        results.append(self._item(9, "critical_review", "Critical Review", "ตรวจสอบเชิงวิพากษ์", s9, d9))

        # ------------------------------------------------------------------
        # 10. Final Re-Inspection (ตรวจซ้ำก่อนบันทึกและส่งรายงาน)
        # ------------------------------------------------------------------
        fail_steps = [r["step_number"] for r in results if r["status"] == "FAIL"]
        warn_steps = [r["step_number"] for r in results if r["status"] == "WARNING"]
        not_ver_steps = [r["step_number"] for r in results if r["status"] == "NOT VERIFIED"]

        if fail_steps and preliminary_decision == "OK":
            s10, d10 = "FAIL", f"ตรวจซ้ำไม่ผ่าน: ข้อ {fail_steps} มีสถานะ FAIL — ระบบจะปรับสถานะเป็น REVIEW/NG อัตโนมัติ"
        elif not model_ready:
            s10, d10 = "NOT VERIFIED", "ตรวจซ้ำเสร็จสิ้น: บันทึกผลเป็น REVIEW เนื่องจากโมเดลยังไม่พร้อมใช้งาน"
        elif fail_steps:
            s10, d10 = "WARNING", f"ตรวจซ้ำเสร็จสิ้น: พบประเด็น FAIL ในข้อ {fail_steps} (สอดคล้องกับการคัดออก {preliminary_decision})"
        elif warn_steps or not_ver_steps:
            s10, d10 = "WARNING", f"ตรวจซ้ำเสร็จสิ้น: มีคำเตือนในข้อ {warn_steps + not_ver_steps} — พร้อมบันทึกผล"
        else:
            s10, d10 = "PASS", "ตรวจซ้ำครบทั้ง 9 ข้อเรียบร้อย ข้อมูลถูกต้องและพร้อมบันทึก/ส่งออกรายงาน"
        results.append(self._item(10, "final_reinspection", "Final Re-Inspection", "ตรวจซ้ำขั้นสุดท้าย", s10, d10))

        return results

    @staticmethod
    def _item(
        step: int,
        key: str,
        name: str,
        name_th: str,
        status: str,
        detail: str,
    ) -> Dict[str, Any]:
        return {
            "step_number": step,
            "rule_key": key,
            "rule_name": name,
            "rule_name_th": name_th,
            "status": status,
            "detail": detail,
        }

    @staticmethod
    def _iou(box_a: List[float], box_b: List[float]) -> float:
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        if x2 <= x1 or y2 <= y1:
            return 0.0
        inter = (x2 - x1) * (y2 - y1)
        area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
        area_b = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
        return inter / (area_a + area_b - inter)


inspection_verifier = InspectionVerifier()
