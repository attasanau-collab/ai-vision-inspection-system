"""
Decision Engine — Combines AI Vision + OpenCV + Metrology + Product Rules + 10-Point Verification.
Produces strict QA verdicts: OK | NG | REVIEW.

Golden Rule:
  NEVER return OK if:
   - No trained model (YOLO or 10-image reference model) is ready
   - Required Product ID is missing
   - Any confirmed defect exceeds max_allowed_defects
   - Calibrated metrology fails tolerance
   - Critical verification rules fail or image is unusable
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .verification import inspection_verifier


class DecisionEngine:
    def evaluate(
        self,
        product_info: Dict[str, Any],
        product_standard: Optional[Dict[str, Any]],
        ai_result: Dict[str, Any],
        opencv_result: Dict[str, Any],
        measurement_result: Dict[str, Any],
        rules: Dict[str, Any],
        settings: Dict[str, Any],
    ) -> Tuple[str, str, List[Dict[str, Any]]]:
        model_ready = bool(ai_result.get("model_ready", False))
        detections = ai_result.get("detections", [])
        defect_dets = [d for d in detections if d.get("status_tag") != "OK"]
        ok_dets = [d for d in detections if d.get("status_tag") == "OK"]
        quality = opencv_result.get("quality", {})

        max_allowed = int(rules.get("max_allowed_defects", {}).get("value", "0"))
        min_conf_ng = float(rules.get("min_confidence_for_ng", {}).get("value", settings.get("confidence_threshold", 0.35)))
        review_band = float(rules.get("low_confidence_review_band", {}).get("value", "0.55"))
        require_product_id = str(rules.get("require_product_id", {}).get("value", "true")).lower() == "true"

        confirmed_defects = [d for d in defect_dets if float(d.get("confidence", 0.0)) >= min_conf_ng]
        borderline_defects = [d for d in confirmed_defects if float(d.get("confidence", 0.0)) < review_band]
        high_conf_defects = [d for d in confirmed_defects if float(d.get("confidence", 0.0)) >= review_band]

        # Step 1: Preliminary Decision
        reasons: List[str] = []
        if not model_ready:
            preliminary = "REVIEW"
            reasons.append("โมเดลตรวจจับตำหนิยังไม่พร้อม (กรุณาเทรน 10 ภาพในหน้า Settings หรืออัปโหลดไฟล์ best.pt)")
        elif len(high_conf_defects) > max_allowed:
            preliminary = "NG"
            summary_cls = ", ".join(sorted({d["class_name"] for d in high_conf_defects}))
            reasons.append(f"พบตำหนิยืนยัน {len(high_conf_defects)} จุด ({summary_cls})")
        elif measurement_result.get("within_tolerance") is False:
            preliminary = "NG"
            reasons.append("ขนาดชิ้นงานเกินค่าความคลาดเคลื่อนมาตรฐาน")
        elif require_product_id and not str(product_info.get("product_id", "")).strip():
            preliminary = "REVIEW"
            reasons.append("ไม่มีข้อมูล Product ID ที่จำเป็น")
        elif len(borderline_defects) > 0:
            preliminary = "REVIEW"
            reasons.append(
                f"พบจุดสงสัย {len(borderline_defects)} จุด (ความมั่นใจต่ำกว่า {int(review_band * 100)}%) ควรตรวจสอบด้วยสายตา"
            )
        elif quality.get("is_blurry"):
            preliminary = "REVIEW"
            reasons.append("ภาพถ่ายไม่คมชัดพอ (Blurry) ควรถ่ายภาพใหม่")
        elif len(defect_dets) == 0 and len(ok_dets) == 0:
            preliminary = "REVIEW"
            reasons.append("ไม่พบกรอบชิ้นงานที่ยืนยันได้ในภาพ (กรุณาจัดตำแหน่งชิ้นงานให้อยู่ในเฟรมหรือเพิ่มภาพเทรน)")
        else:
            preliminary = "OK"
            reasons.append(f"ชิ้นงานผ่านเกณฑ์มาตรฐาน (ยืนยันพื้นที่ปกติ {len(ok_dets)} จุด ไม่พบตำหนิ)")

        # Step 2: Run 10-Point Verification
        verifications = inspection_verifier.verify_all(
            product_info=product_info,
            product_standard=product_standard,
            ai_result=ai_result,
            opencv_result=opencv_result,
            measurement_result=measurement_result,
            preliminary_decision=preliminary,
            rules=rules,
            settings=settings,
        )

        # Step 3: Safety Guardrail — downgrade OK to REVIEW if critical verification failed or contradicted
        final_decision = preliminary
        if final_decision == "OK":
            critical_fails = [
                v for v in verifications if v["status"] == "FAIL" and v["step_number"] in (1, 3, 4, 5, 7, 8, 9)
            ]
            contradiction_warn = any(
                v["step_number"] == 2 and v["status"] in ("WARNING", "FAIL") for v in verifications
            )
            if critical_fails:
                final_decision = "REVIEW"
                reasons.append(
                    "ปรับสถานะเป็น REVIEW โดยระบบตรวจสอบ 10 ข้อ: "
                    + ", ".join(v["rule_name"] for v in critical_fails)
                )
            elif contradiction_warn:
                final_decision = "REVIEW"
                reasons.append("ปรับสถานะเป็น REVIEW เนื่องจากพบความขัดแย้งระหว่าง AI และ OpenCV")

        return final_decision, " | ".join(reasons), verifications


decision_engine = DecisionEngine()
