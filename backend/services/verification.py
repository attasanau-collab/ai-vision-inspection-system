"""
10-Point Inspection Verification Engine (Pure Python Deterministic QA Rules).
Mirrors frontend/js/decision_engine.js verifyAll() identically:
  - Allowed decisions: OK | NG | REVIEW | NOT_VERIFIED
  - Allowed rule statuses: PASS | WARNING | FAIL | NOT VERIFIED
  - Verifies ALL 4 models: PatchCore (Raw Distance + Baseline), AI Vision Judge, YOLO (AVAILABLE/NOT_AVAILABLE), OpenCV + 5-Metric Shape
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def _fmt(v: Any, digits: int = 3) -> str:
    try:
        return f"{float(v):.{digits}f}" if v is not None else "N/A"
    except Exception:
        return "N/A"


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
        ai_judge: Optional[Dict[str, Any]] = None,
        shape_analysis: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []

        boxes = ai_result.get("boxes", ai_result.get("detections", []))
        defect_boxes = [d for d in boxes if d.get("status_tag") != "OK"]
        ok_boxes = [d for d in boxes if d.get("status_tag") == "OK"]

        model_ready = bool(ai_result.get("model_ready", False))
        inference_error = ai_result.get("error")
        yolo_ready = bool(ai_result.get("yolo_ready", False))
        pc_ready = bool(ai_result.get("patchcore_ready", False))
        pc_anomalous = bool(ai_result.get("patchcore_anomalous", False))
        pc_borderline = bool(ai_result.get("patchcore_borderline", False))
        pc_hard_ng = bool(ai_result.get("patchcore_hard_ng", False))
        score = ai_result.get("score")
        threshold = ai_result.get("threshold")
        baseline = ai_result.get("baseline") or {}

        judge = ai_judge or {}
        judge_avail = bool(judge.get("available", False))
        judge_assess = str(judge.get("assessment", "UNCERTAIN")).upper()
        judge_conf = float(judge.get("confidence", 0.0) or 0.0)

        shape = shape_analysis or opencv_result.get("shape_completeness") or {}
        img_w = int(opencv_result.get("image_width", 0))
        img_h = int(opencv_result.get("image_height", 0))
        quality = opencv_result.get("quality", {})
        fg = opencv_result.get("foreground_isolation", {})

        # 1. Fact Checking
        if inference_error:
            err_msg = inference_error.get("message", str(inference_error)) if isinstance(inference_error, dict) else str(inference_error)
            s1, d1 = "FAIL", f"การประมวลผลโมเดลล้มเหลว (Inference Error): {err_msg}"
        elif not model_ready:
            reason = ai_result.get("unready_reason") or "ยังไม่มีโมเดลหลักพร้อมใช้งาน (YOLO .pt หรือ PatchCore)"
            s1, d1 = "NOT VERIFIED", f"โมเดลยังไม่พร้อม: {reason} — ห้ามออกผล OK หรือสร้างกรอบจำลอง"
        elif img_w < 100 or img_h < 100:
            s1, d1 = "FAIL", f"ขนาดภาพเล็กเกินไป ({img_w}x{img_h}px)"
        elif quality.get("is_blurry") or quality.get("lighting_issue"):
            issues = []
            if quality.get("is_blurry"):
                issues.append(f"ภาพเบลอ (Sharpness={quality.get('sharpness_score')})")
            if quality.get("lighting_issue"):
                issues.append(f"แสงผิดปกติ (Brightness={quality.get('brightness_mean')})")
            s1, d1 = "WARNING", f"คุณภาพภาพอาจกระทบความแม่นยำ: {', '.join(issues)}"
        else:
            ev = [f"ภาพจริง {img_w}x{img_h}px"]
            if pc_ready:
                ev.append(f"PatchCore Raw={_fmt(score)} / EffTh={_fmt(threshold)}")
            if judge_avail:
                ev.append(f"AI Vision Judge={judge_assess} ({int(judge_conf * 100)}%)")
            ev.append(f"YOLO={f'{len(defect_boxes)} defects' if yolo_ready else 'NOT_AVAILABLE'}")
            s1, d1 = "PASS", "ยืนยันข้อมูลจริงครบถ้วน: " + " · ".join(ev)
        results.append(self._item(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", s1, d1))

        # 2. Contradiction Detection
        if inference_error or not model_ready:
            s2, d2 = "NOT VERIFIED", "ไม่สามารถตรวจสอบความขัดแย้งระหว่างโมเดลได้เนื่องจากโมเดลหลักไม่พร้อม"
        else:
            contradictions = []
            if pc_ready and judge_avail:
                if pc_anomalous and judge_assess == "OK" and judge_conf >= 0.70:
                    contradictions.append(f"PatchCore พบความแตกต่าง ({_fmt(score)} vs {_fmt(threshold)}) แต่ AI Vision Judge ประเมิน OK ({int(judge_conf * 100)}%)")
                elif not pc_anomalous and not pc_borderline and judge_assess == "NOK" and judge_conf >= 0.70:
                    contradictions.append(f"PatchCore ปกติ ({_fmt(score)} < {_fmt(threshold)}) แต่ AI Vision Judge พบตำหนิ ({int(judge_conf * 100)}%)")
            if shape.get("status") == "FAIL" and judge_avail and judge_assess == "OK" and judge.get("completeness") == "COMPLETE" and judge_conf >= 0.80:
                contradictions.append("Shape Analysis ระบุไม่สมบูรณ์ แต่ AI Vision Judge เห็นว่าชิ้นงานสมบูรณ์")
            if yolo_ready and pc_ready:
                if len(defect_boxes) == 0 and pc_hard_ng:
                    contradictions.append(f"PatchCore เกิน Hard Threshold ({_fmt(score)}) แต่ YOLO ไม่พบกรอบตำหนิ")
                elif len(defect_boxes) > 0 and not pc_anomalous:
                    contradictions.append(f"YOLO พบตำหนิ {len(defect_boxes)} จุด แต่ PatchCore ปกติ")
            if contradictions:
                s2, d2 = "WARNING", "พบความเห็นต่างระหว่างโมเดล: " + "; ".join(contradictions)
            else:
                s2, d2 = "PASS", "ผลจาก PatchCore, AI Vision Judge, YOLO และ OpenCV สอดคล้องกัน"
        results.append(self._item(2, "contradiction_detection", "Contradiction Detection", "ตรวจหาข้อมูลขัดแย้ง", s2, d2))

        # 3. Logic Error Detection
        logic_errors = []
        if preliminary_decision == "OK" and (not model_ready or inference_error):
            logic_errors.append("ห้ามตัดสิน OK เมื่อโมเดลหลักไม่พร้อมหรือเกิดข้อผิดพลาด")
        if preliminary_decision == "OK" and (len(defect_boxes) > 0 or pc_hard_ng):
            logic_errors.append("ห้ามตัดสิน OK เมื่อพบตำหนิยืนยันหรือค่า Distance เกิน Hard Threshold")
        if preliminary_decision == "OK" and measurement_result.get("within_tolerance") is False:
            logic_errors.append("ห้ามตัดสิน OK เมื่อขนาดเกินเกณฑ์ความคลาดเคลื่อน")
        if logic_errors:
            s3, d3 = "FAIL", "พบข้อผิดพลาดเชิงตรรกะ: " + "; ".join(logic_errors)
        else:
            s3, d3 = "PASS", f"ตรรกะการตัดสิน ({preliminary_decision}) ถูกต้องตาม Unified Decision Contract"
        results.append(self._item(3, "logic_error_detection", "Logic Error Detection", "ตรวจความสมเหตุสมผล", s3, d3))

        # 4. Calculation Verification
        if inference_error or not model_ready:
            s4, d4 = "NOT VERIFIED", "ไม่สามารถยืนยันค่า Score / Baseline ได้เนื่องจากไม่มีผล Inference"
        else:
            parts = []
            if pc_ready:
                parts.append(
                    f"Raw={_fmt(score)}, Mean={_fmt(baseline.get('ok_baseline_mean'))}, Max={_fmt(baseline.get('ok_baseline_max'))}, Std={_fmt(baseline.get('ok_baseline_std'))}, EffTh={_fmt(threshold)}"
                )
            if shape.get("checked"):
                parts.append(
                    f"Shape 5-Metric: AR={shape.get('test_ar')}, Fill={shape.get('test_fill')}, Sim={shape.get('shape_similarity')}, Orient={shape.get('orientation_deg')}°"
                )
            if measurement_result.get("within_tolerance") is False or shape.get("status") == "FAIL":
                s4 = "FAIL"
            elif shape.get("status") == "WARNING":
                s4 = "WARNING"
            else:
                s4 = "PASS"
            d4 = " | ".join(parts) if parts else f"ยืนยันค่า score={_fmt(score)} / threshold={_fmt(threshold)}"
        results.append(self._item(4, "calculation_verification", "Calculation Verification", "ตรวจตัวเลขและการคำนวณ", s4, d4))

        # 5. Missing Information
        missing_fields = []
        if not str(product_info.get("product_id", "")).strip():
            missing_fields.append("Product ID")
        if not str(product_info.get("product_name", "")).strip():
            missing_fields.append("Product Name")
        if not judge_avail:
            missing_fields.append("AI Vision Judge API Key (Server Env)")
        if missing_fields:
            s5, d5 = "WARNING", f"ข้อมูลหรือโมดูลเสริมที่ยังไม่ได้ระบุ: {', '.join(missing_fields)}"
        else:
            s5, d5 = "PASS", "ข้อมูลระบุตัวตนชิ้นงานและโมดูลตรวจสอบครบถ้วน"
        results.append(self._item(5, "missing_information", "Missing Information", "ตรวจข้อมูลที่ขาดหาย", s5, d5))

        # 6. Consistency Checking
        inconsistencies = []
        if product_standard:
            if product_info.get("part_number") and product_standard.get("part_number"):
                if product_info["part_number"].strip().lower() != product_standard["part_number"].strip().lower():
                    inconsistencies.append(f"Part Number ไม่ตรงมาตรฐาน ({product_info['part_number']} vs {product_standard['part_number']})")
        fake_pc_boxes = [b for b in boxes if str(b.get("source", "")).startswith("patchcore")]
        if fake_pc_boxes:
            inconsistencies.append("พบกรอบปลอมจาก PatchCore Heatmap")
        if inconsistencies:
            s6, d6 = ("FAIL" if fake_pc_boxes else "WARNING"), "; ".join(inconsistencies)
        else:
            s6, d6 = "PASS", f"บทบาทโมเดลถูกต้อง: PatchCore, AI Judge ({judge.get('provider', 'N/A')}), YOLO ({'AVAILABLE' if yolo_ready else 'NOT_AVAILABLE'}), OpenCV"
        results.append(self._item(6, "consistency_checking", "Consistency Checking", "ตรวจความสอดคล้อง", s6, d6))

        # 7. Risk Assessment
        high_risk_classes = {"crack", "missing part", "missing_part", "broken", "fracture", "tear", "incomplete"}
        high_risk_yolo = [d for d in defect_boxes if str(d.get("label", d.get("class_name", ""))).strip().lower() in high_risk_classes]
        high_risk_judge = any(str(d.get("severity", "")).upper() == "HIGH" or str(d.get("type", "")).lower() in high_risk_classes for d in (judge.get("defects") or []))
        if inference_error or not model_ready:
            s7, d7 = "FAIL", "ความเสี่ยงสูง: โมเดลหลักไม่พร้อมหรือล้มเหลว"
        elif high_risk_yolo or high_risk_judge or shape.get("status") == "FAIL":
            s7, d7 = "FAIL", "ความเสี่ยงวิกฤต (Critical Defect / Incomplete Part): พบตำหนิระดับสูงหรือชิ้นงานไม่สมบูรณ์"
        elif preliminary_decision == "NG":
            s7, d7 = "WARNING", "ความเสี่ยงระดับกลาง: พบความผิดปกติจากโมเดล ควรคัดแยกตรวจสอบ"
        elif preliminary_decision == "REVIEW":
            s7, d7 = "WARNING", "ความเสี่ยงระดับเฝ้าระวัง: ผลก้ำกึ่งหรือสภาพภาพไม่สมบูรณ์ แนะนำให้ตรวจซ้ำ"
        else:
            s7, d7 = "PASS", "ระดับความเสี่ยงต่ำ: ชิ้นงานสมบูรณ์และอยู่ในเกณฑ์มาตรฐาน"
        results.append(self._item(7, "risk_assessment", "Risk Assessment", "ประเมินความเสี่ยง", s7, d7))

        # 8. Output Verification
        valid_decisions = {"OK", "NG", "REVIEW", "NOT_VERIFIED"}
        if preliminary_decision not in valid_decisions or ((not model_ready or inference_error) and preliminary_decision == "OK"):
            s8, d8 = "FAIL", f"ผลลัพธ์ '{preliminary_decision}' ฝ่าฝืน Unified Decision Contract"
        else:
            s8, d8 = "PASS", f"Contract ถูกต้อง (Decision={preliminary_decision}, YOLO={'AVAILABLE' if yolo_ready else 'NOT_AVAILABLE'})"
        results.append(self._item(8, "output_verification", "Output Verification", "ตรวจผลลัพธ์ตามมาตรฐาน QA", s8, d8))

        # 9. Critical Review
        critiques = []
        if inference_error:
            critiques.append(f"Inference Error: {inference_error}")
        elif not model_ready:
            critiques.append("ต้องเตรียมโมเดล CV หลัก (PatchCore หรือ YOLO .pt) ก่อนใช้งานจริง")
        if fg.get("used") and (not fg.get("found") or fg.get("suspect_clip")):
            critiques.append("Foreground Isolation อาจตัดขอบชิ้นงานผิด — ตรวจสอบแท็บ FG Debug")
        if quality.get("is_blurry"):
            critiques.append("ภาพเบลออาจพลาดตำหนิขนาดเล็ก")
        if quality.get("lighting_issue"):
            critiques.append("สภาพแสงต่างจากมาตรฐาน อาจทำให้ PatchCore Distance สูงขึ้น")
        if pc_ready and int(baseline.get("ok_count", 99) or 99) < 4:
            critiques.append(f"จำนวนภาพ OK ที่เทรนมีน้อย ({baseline.get('ok_count')} รูป) แนะนำเพิ่มเป็น 5–10 มุม/สภาพแสง")

        if inference_error or not model_ready:
            s9, d9 = "FAIL", "ประเด็นสำคัญ: " + "; ".join(critiques)
        elif critiques:
            s9, d9 = "WARNING", "ข้อควรระวัง: " + "; ".join(critiques)
        else:
            s9, d9 = "PASS", "ไม่พบจุดอ่อนสำคัญจากการตรวจสอบเชิงวิพากษ์"
        results.append(self._item(9, "critical_review", "Critical Review", "ตรวจสอบเชิงวิพากษ์", s9, d9))

        # 10. Final Re-Inspection
        fail_steps = [r["step_number"] for r in results if r["status"] == "FAIL"]
        warn_steps = [r["step_number"] for r in results if r["status"] == "WARNING"]
        if inference_error or not model_ready:
            s10, d10 = "NOT VERIFIED", f"ตรวจซ้ำเสร็จสิ้น: คืนสถานะ NOT_VERIFIED"
        elif fail_steps and preliminary_decision == "OK":
            s10, d10 = "FAIL", f"ตรวจซ้ำไม่ผ่าน: ข้อ {fail_steps} มีสถานะ FAIL — ไม่อนุญาตให้ออกผล OK"
        elif fail_steps or warn_steps:
            s10, d10 = "WARNING", f"ตรวจซ้ำเสร็จสิ้น: มีข้อสังเกตในข้อ {fail_steps + warn_steps} (ผลสรุป {preliminary_decision})"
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
