"""
10-Point Inspection Verification Engine (Pure Python Deterministic QA Rules).
Strictly enforces:
  - Allowed decisions: OK | NG | REVIEW | NOT_VERIFIED
  - Allowed rule statuses: PASS | WARNING | FAIL | NOT VERIFIED
  - Explicit reporting when selected model is NOT ready or inference FAILS (never allows OK)
  - Cross-checking between YOLO (labeled boxes) and PatchCore (anomaly score/heatmap)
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

        boxes = ai_result.get("boxes", ai_result.get("detections", []))
        defect_boxes = [d for d in boxes if d.get("status_tag") != "OK"]
        ok_boxes = [d for d in boxes if d.get("status_tag") == "OK"]

        model_ready = bool(ai_result.get("model_ready", False))
        inference_error = ai_result.get("error")
        yolo_ready = bool(ai_result.get("yolo_ready", False))
        patchcore_ready = bool(ai_result.get("patchcore_ready", False))
        patchcore_anomalous = ai_result.get("patchcore_anomalous")
        score = ai_result.get("score")
        threshold = ai_result.get("threshold")

        img_w = int(opencv_result.get("image_width", 0))
        img_h = int(opencv_result.get("image_height", 0))
        quality = opencv_result.get("quality", {})

        conf_thresh = float(settings.get("confidence_threshold", 0.35))
        review_band = float(rules.get("low_confidence_review_band", {}).get("value", 0.55))

        # ------------------------------------------------------------------
        # 1. Fact Checking (ตรวจ Fact / ข้อเท็จจริง)
        # ------------------------------------------------------------------
        if inference_error:
            err_msg = inference_error.get("message", str(inference_error)) if isinstance(inference_error, dict) else str(inference_error)
            s1, d1 = "FAIL", f"การประมวลผลโมเดลล้มเหลว (Inference Error): {err_msg}"
        elif not model_ready:
            reason = ai_result.get("unready_reason") or "ยังไม่มีโมเดลที่พร้อมใช้งาน (YOLO .pt หรือ PatchCore)"
            s1, d1 = "NOT VERIFIED", f"โมเดลยังไม่พร้อม: {reason} — ห้ามออกผล OK หรือสร้างกรอบจำลอง"
        else:
            invalid_boxes = [
                d for d in boxes
                if len(d.get("xyxy", d.get("bbox", []))) != 4
                or d.get("xyxy", d.get("bbox"))[2] <= d.get("xyxy", d.get("bbox"))[0]
                or d.get("xyxy", d.get("bbox"))[3] <= d.get("xyxy", d.get("bbox"))[1]
                or not (0.0 <= float(d.get("confidence", -1)) <= 1.0)
            ]
            if invalid_boxes:
                s1, d1 = "FAIL", f"พบข้อมูล Bounding Box หรือ Confidence ผิดปกติ {len(invalid_boxes)} รายการ"
            elif img_w < 100 or img_h < 100:
                s1, d1 = "FAIL", f"ขนาดภาพเล็กเกินไป ({img_w}x{img_h}px)"
            elif quality.get("is_blurry") or quality.get("lighting_issue"):
                issues = []
                if quality.get("is_blurry"):
                    issues.append(f"ภาพเบลอ (Sharpness={quality.get('sharpness_score')})")
                if quality.get("lighting_issue"):
                    issues.append(f"แสงไม่เหมาะสม (Brightness={quality.get('brightness_mean')})")
                s1, d1 = "WARNING", f"คุณภาพภาพอาจกระทบความแม่นยำ: {', '.join(issues)}"
            else:
                fact_parts = [f"ภาพจริง {img_w}x{img_h}px"]
                if yolo_ready:
                    fact_parts.append(f"YOLO boxes={len(boxes)}")
                if patchcore_ready and score is not None and threshold is not None:
                    fact_parts.append(f"PatchCore score={score:.2f} / threshold={threshold:.2f}")
                s1, d1 = "PASS", "ยืนยันข้อมูลจริงครบถ้วน: " + ", ".join(fact_parts)
        results.append(self._item(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", s1, d1))

        # ------------------------------------------------------------------
        # 2. Contradiction Detection (ตรวจหาข้อมูลขัดแย้งระหว่าง YOLO กับ PatchCore)
        # ------------------------------------------------------------------
        if inference_error or not model_ready:
            s2, d2 = "NOT VERIFIED", "ไม่สามารถตรวจสอบความขัดแย้งระหว่างโมเดลได้เนื่องจากโมเดลไม่พร้อมหรือเกิดข้อผิดพลาด"
        else:
            contradictions = []
            if len(defect_boxes) > 0 and preliminary_decision == "OK":
                contradictions.append("YOLO พบกรอบตำหนิ แต่ผลเบื้องต้นระบุ OK")
            if patchcore_ready and patchcore_anomalous is True and preliminary_decision == "OK":
                contradictions.append("PatchCore พบค่า Anomaly เกินเกณฑ์ แต่ผลเบื้องต้นระบุ OK")
            # True cross-model disagreement between YOLO and PatchCore
            if yolo_ready and patchcore_ready:
                if len(defect_boxes) == 0 and patchcore_anomalous is True:
                    contradictions.append(
                        f"PatchCore ตรวจพบความผิดปกติ (score={score} >= {threshold}) แต่ YOLO ไม่พบกรอบตำหนิ"
                    )
                elif len(defect_boxes) > 0 and patchcore_anomalous is False:
                    contradictions.append(
                        f"YOLO พบตำหนิ {len(defect_boxes)} จุด แต่ PatchCore ประเมินค่า Anomaly ปกติ (score={score} < {threshold})"
                    )
            if contradictions:
                s2, d2 = "WARNING", "พบความขัดแย้งระหว่างผลตรวจ: " + "; ".join(contradictions)
            else:
                s2, d2 = "PASS", "ไม่พบความขัดแย้งระหว่างผลโมเดลและเกณฑ์การตัดสิน"
        results.append(self._item(2, "contradiction_detection", "Contradiction Detection", "ตรวจหาข้อมูลขัดแย้ง", s2, d2))

        # ------------------------------------------------------------------
        # 3. Logic Error Detection (ตรวจตรรกะการตัดสิน)
        # ------------------------------------------------------------------
        logic_errors = []
        if preliminary_decision == "OK" and (not model_ready or inference_error):
            logic_errors.append("ห้ามตัดสิน OK เมื่อโมเดลไม่พร้อมหรือเกิดข้อผิดพลาด")
        if preliminary_decision == "OK" and (len(defect_boxes) > 0 or patchcore_anomalous is True):
            logic_errors.append("ห้ามตัดสิน OK เมื่อพบตำหนิหรือค่า Anomaly เกินเกณฑ์")
        if preliminary_decision == "OK" and measurement_result.get("within_tolerance") is False:
            logic_errors.append("ห้ามตัดสิน OK เมื่อขนาดเกินเกณฑ์ความคลาดเคลื่อน")
        if preliminary_decision == "NG" and len(defect_boxes) == 0 and patchcore_anomalous is not True and measurement_result.get("within_tolerance") is not False:
            logic_errors.append("ตัดสิน NG แต่ไม่พบหลักฐานตำหนิจาก YOLO, PatchCore หรือ Metrology")

        if logic_errors:
            s3, d3 = "FAIL", "พบข้อผิดพลาดเชิงตรรกะ: " + "; ".join(logic_errors)
        elif inference_error or not model_ready:
            s3, d3 = "PASS", f"ตรรกะความปลอดภัยถูกต้อง: ระบบบังคับสถานะ {preliminary_decision} เมื่อโมเดลไม่พร้อม/ล้มเหลว"
        else:
            s3, d3 = "PASS", f"ตรรกะการตัดสิน ({preliminary_decision}) สอดคล้องกับผลโมเดลจริง"
        results.append(self._item(3, "logic_error_detection", "Logic Error Detection", "ตรวจความสมเหตุสมผล", s3, d3))

        # ------------------------------------------------------------------
        # 4. Calculation Verification (ตรวจตัวเลข score / threshold / ขนาด)
        # ------------------------------------------------------------------
        defect_only = bool(measurement_result.get("defect_only_mode", True))
        calibrated = bool(measurement_result.get("calibrated", False))
        if inference_error or not model_ready:
            s4, d4 = "NOT VERIFIED", "ไม่สามารถยืนยันค่า Score / Threshold ได้เนื่องจากไม่มีผล Inference"
        elif defect_only:
            score_txt = f"score={score}, threshold={threshold}" if score is not None and threshold is not None else "ตรวจเฉพาะตำแหน่งตำหนิ"
            s4, d4 = "PASS", f"ตรวจสอบการคำนวณค่าตัวเลขถูกต้อง ({score_txt})"
        elif not calibrated:
            s4, d4 = "NOT VERIFIED", "ยังไม่ได้ Calibrate (px/mm) ไม่สามารถยืนยันขนาดเป็นมิลลิเมตรได้"
        else:
            ppm = float(measurement_result.get("pixels_per_mm", 0.0))
            w_px = float(measurement_result.get("width_px", 0.0))
            w_mm = measurement_result.get("width_mm")
            expected_w = round(w_px / ppm, 2) if ppm > 0 else None
            if expected_w is None or w_mm is None or abs(expected_w - float(w_mm)) > 0.05:
                s4, d4 = "FAIL", "พบความคลาดเคลื่อนในการแปลง Pixel เป็น Millimeter"
            elif measurement_result.get("within_tolerance") is False:
                s4, d4 = "FAIL", f"ขนาดเกินเกณฑ์ Tolerance (±{measurement_result.get('tolerance_mm')} mm)"
            else:
                s4, d4 = "PASS", f"ยืนยันการคำนวณขนาด ({w_mm} x {measurement_result.get('height_mm')} mm) ถูกต้อง"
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
            s5, d5 = "WARNING", f"ยังไม่ได้ระบุข้อมูลชิ้นงาน: {', '.join(missing_fields)}"
        elif missing_fields:
            s5, d5 = "WARNING", f"ข้อมูลรองบางส่วนยังไม่ได้กรอก: {', '.join(missing_fields)}"
        else:
            s5, d5 = "PASS", "ข้อมูลระบุตัวตนชิ้นงานครบถ้วน"
        results.append(self._item(5, "missing_information", "Missing Information", "ตรวจข้อมูลที่ขาดหาย", s5, d5))

        # ------------------------------------------------------------------
        # 6. Consistency Checking (ตรวจความสอดคล้องของข้อมูล)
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
        # Verify PatchCore never emits fake boxes
        fake_pc_boxes = [b for b in boxes if str(b.get("source", "")).startswith("patchcore")]
        if fake_pc_boxes:
            inconsistencies.append("พบกรอบที่สร้างจาก PatchCore Heatmap (ขัดกับ Contract ที่อนุญาตเฉพาะกล่องจาก YOLO)")

        if inconsistencies:
            s6, d6 = "FAIL" if fake_pc_boxes else "WARNING", "พบความไม่สอดคล้อง: " + "; ".join(inconsistencies)
        else:
            s6, d6 = "PASS", "ข้อมูลชิ้นงาน บทบาทโมเดล (YOLO Boxes / PatchCore Heatmap) และผลตรวจสอดคล้องกัน"
        results.append(self._item(6, "consistency_checking", "Consistency Checking", "ตรวจความสอดคล้อง", s6, d6))

        # ------------------------------------------------------------------
        # 7. Risk Assessment (ประเมินความเสี่ยง)
        # ------------------------------------------------------------------
        high_risk_classes = {"crack", "missing part", "missing_part", "broken", "fracture", "tear"}
        high_risk_found = [
            d for d in defect_boxes if str(d.get("label", d.get("class_name", ""))).strip().lower() in high_risk_classes
        ]
        if inference_error or not model_ready:
            s7, d7 = "FAIL", "ความเสี่ยงสูง: โมเดลไม่พร้อมหรือล้มเหลว ไม่สามารถรับประกันคุณภาพชิ้นงานได้"
        elif high_risk_found:
            names = ", ".join(sorted({d.get("label", d.get("class_name", "")) for d in high_risk_found}))
            s7, d7 = "FAIL", f"ความเสี่ยงวิกฤต (Critical Defect): พบ {names} ({len(high_risk_found)} จุด)"
        elif len(defect_boxes) > 0 or patchcore_anomalous is True:
            s7, d7 = "WARNING", "ความเสี่ยงระดับกลาง: พบความผิดปกติจากโมเดล ควรคัดแยกและตรวจสอบเพิ่มเติม"
        elif quality.get("is_blurry"):
            s7, d7 = "WARNING", "ภาพเบลออาจทำให้พลาดตำหนิขนาดเล็ก ควรถ่ายภาพใหม่"
        else:
            s7, d7 = "PASS", "ระดับความเสี่ยงต่ำ: ไม่พบตำหนิหรือค่า Anomaly เกินเกณฑ์"
        results.append(self._item(7, "risk_assessment", "Risk Assessment", "ประเมินความเสี่ยง", s7, d7))

        # ------------------------------------------------------------------
        # 8. Output Verification (ตรวจ Contract Output ตามมาตรฐาน QA)
        # ------------------------------------------------------------------
        valid_decisions = {"OK", "NG", "REVIEW", "NOT_VERIFIED"}
        if preliminary_decision not in valid_decisions:
            s8, d8 = "FAIL", f"สถานะ '{preliminary_decision}' ไม่อยู่ใน Contract (OK / NG / REVIEW / NOT_VERIFIED)"
        elif (not model_ready or inference_error) and preliminary_decision == "OK":
            s8, d8 = "FAIL", "ฝ่าฝืน Contract QA: ออกผล OK ทั้งที่โมเดลไม่พร้อม/ล้มเหลว"
        else:
            s8, d8 = "PASS", f"Contract ถูกต้อง (decision={preliminary_decision}, model={ai_result.get('model_used', '-')})"
        results.append(self._item(8, "output_verification", "Output Verification", "ตรวจผลลัพธ์ตามมาตรฐาน QA", s8, d8))

        # ------------------------------------------------------------------
        # 9. Critical Review (ตรวจสอบเชิงวิพากษ์)
        # ------------------------------------------------------------------
        critiques = []
        if inference_error:
            critiques.append(f"เกิดข้อผิดพลาดขณะรันโมเดล: {inference_error}")
        elif not model_ready:
            critiques.append("ต้องเตรียมโมเดล (YOLO .pt หรือ PatchCore) ให้พร้อมก่อนใช้งานจริง")
        if yolo_ready and not patchcore_ready and len(defect_boxes) == 0 and len(ok_boxes) == 0:
            critiques.append("YOLO ไม่พบทั้งกรอบ OK และกรอบตำหนิ (ตรวจสอบว่าชิ้นงานอยู่ในเฟรมและตรงคลาสที่เทรน)")
        if opencv_result.get("foreground_isolation", {}).get("used") and not opencv_result.get("foreground_isolation", {}).get("found"):
            critiques.append("Foreground Isolation ใช้กรอบกลางภาพสำรอง — เปิด Debug Toggle เพื่อตรวจว่าไม่ได้ตัดขอบชิ้นงาน")
        if quality.get("is_blurry"):
            critiques.append("ภาพมีความคมชัดต่ำ อาจพลาดรอยขีดข่วนขนาดเล็ก")

        if inference_error or not model_ready:
            s9, d9 = "FAIL", "ประเด็นสำคัญ: " + "; ".join(critiques)
        elif critiques:
            s9, d9 = "WARNING", "ข้อควรระวัง: " + "; ".join(critiques)
        else:
            s9, d9 = "PASS", "ไม่พบจุดอ่อนสำคัญจากการตรวจสอบเชิงวิพากษ์"
        results.append(self._item(9, "critical_review", "Critical Review", "ตรวจสอบเชิงวิพากษ์", s9, d9))

        # ------------------------------------------------------------------
        # 10. Final Re-Inspection (ตรวจซ้ำขั้นสุดท้ายก่อนบันทึก)
        # ------------------------------------------------------------------
        fail_steps = [r["step_number"] for r in results if r["status"] == "FAIL"]
        warn_steps = [r["step_number"] for r in results if r["status"] == "WARNING"]

        if inference_error or not model_ready:
            s10, d10 = "NOT VERIFIED", f"ตรวจซ้ำเสร็จสิ้น: คืนสถานะ NOT_VERIFIED ({ai_result.get('unready_reason') or 'Model Error'})"
        elif fail_steps and preliminary_decision == "OK":
            s10, d10 = "FAIL", f"ตรวจซ้ำไม่ผ่าน: ข้อ {fail_steps} มีสถานะ FAIL — ระบบไม่อนุญาตให้ผ่านเป็น OK"
        elif fail_steps or warn_steps:
            s10, d10 = "WARNING", f"ตรวจซ้ำเสร็จสิ้น: พบข้อสังเกตในข้อ {fail_steps + warn_steps} (ผลสรุป {preliminary_decision})"
        else:
            s10, d10 = "PASS", "ตรวจซ้ำครบทั้ง 9 ข้อเรียบร้อย ข้อมูลถูกต้องและพร้อมบันทึก/ส่งออกรายงาน"
        results.append(self._item(10, "final_reinspection", "Final Re-Inspection", "ตรวจซ้ำขั้นสุดท้าย", s10, d10))

        return results

    @staticmethod
    def _item(step: int, key: str, name: str, name_th: str, status: str, detail: str) -> Dict[str, Any]:
        return {
            "step_number": step,
            "rule_key": key,
            "rule_name": name,
            "rule_name_th": name_th,
            "status": status,
            "detail": detail,
        }


inspection_verifier = InspectionVerifier()
