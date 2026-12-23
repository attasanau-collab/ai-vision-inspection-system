"""
Decision Engine — Strict Contract Verdict: OK | NG | REVIEW | NOT_VERIFIED.

Strict Rules:
  1. If the selected model is NOT ready OR inference fails -> MUST return "NOT_VERIFIED" (NEVER "OK"!).
  2. YOLO (.pt) provides labeled defect bounding boxes (`boxes: [{label, confidence, xyxy}]`).
  3. PatchCore (Anomalib) provides anomaly screening (`anomaly_score`, `threshold`, `heatmap_url`, `is_anomalous`) — NO fake boxes.
  4. Advisory AI (Groq/Gemini) is strictly explanatory and NEVER decides OK/NG.
  5. Any cross-model contradiction or critical verification failure downgrades OK -> REVIEW.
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
        inference_error = ai_result.get("error")
        boxes = ai_result.get("boxes", ai_result.get("detections", []))
        defect_boxes = [d for d in boxes if d.get("status_tag") != "OK"]
        yolo_ready = bool(ai_result.get("yolo_ready", False))
        patchcore_ready = bool(ai_result.get("patchcore_ready", False))
        patchcore_anomalous = ai_result.get("patchcore_anomalous")
        score = ai_result.get("score")
        threshold = ai_result.get("threshold")
        quality = opencv_result.get("quality", {})

        max_allowed = int(rules.get("max_allowed_defects", {}).get("value", "0"))
        min_conf_ng = float(rules.get("min_confidence_for_ng", {}).get("value", settings.get("confidence_threshold", 0.35)))
        review_band = float(rules.get("low_confidence_review_band", {}).get("value", "0.55"))

        confirmed_defects = [d for d in defect_boxes if float(d.get("confidence", 0.0)) >= min_conf_ng]
        borderline_defects = [d for d in confirmed_defects if float(d.get("confidence", 0.0)) < review_band]
        high_conf_defects = [d for d in confirmed_defects if float(d.get("confidence", 0.0)) >= review_band]

        reasons: List[str] = []

        # 1. Strict NOT_VERIFIED on missing model or inference error
        if inference_error:
            preliminary = "NOT_VERIFIED"
            err_msg = inference_error.get("message", str(inference_error)) if isinstance(inference_error, dict) else str(inference_error)
            reasons.append(f"ไม่สามารถยืนยันผลได้ (Inference Error): {err_msg}")
        elif not model_ready:
            preliminary = "NOT_VERIFIED"
            reasons.append(
                ai_result.get("unready_reason")
                or "โมเดลที่เลือกยังไม่พร้อมใช้งาน (กรุณาเทรน PatchCore หรืออัปโหลดไฟล์ YOLO .pt)"
            )
        # 2. Confirmed NG from YOLO boxes OR PatchCore anomaly threshold OR Metrology tolerance
        elif len(high_conf_defects) > max_allowed:
            preliminary = "NG"
            summary_cls = ", ".join(sorted({d.get("label", d.get("class_name", "Defect")) for d in high_conf_defects}))
            reasons.append(f"YOLO พบตำหนิยืนยัน {len(high_conf_defects)} จุด ({summary_cls})")
            if patchcore_ready and patchcore_anomalous:
                reasons.append(f"PatchCore ยืนยันความผิดปกติ (score={score:.2f} >= {threshold:.2f})")
        elif patchcore_ready and patchcore_anomalous is True and not yolo_ready:
            preliminary = "NG"
            reasons.append(
                f"PatchCore ตรวจพบความผิดปกติเกินเกณฑ์ (anomaly_score={score:.2f} >= threshold={threshold:.2f}) — ดูตำแหน่งในแท็บ Heatmap"
            )
        elif measurement_result.get("within_tolerance") is False:
            preliminary = "NG"
            reasons.append("ขนาดชิ้นงานเกินค่าความคลาดเคลื่อนมาตรฐาน")
        # 3. Cross-model conflict (PatchCore anomalous but YOLO found 0 boxes) -> REVIEW
        elif yolo_ready and patchcore_ready and patchcore_anomalous is True and len(defect_boxes) == 0:
            preliminary = "REVIEW"
            reasons.append(
                f"PatchCore พบค่า Anomaly เกินเกณฑ์ ({score:.2f} >= {threshold:.2f}) แต่ YOLO ไม่พบกรอบตำหนิ — กรุณาตรวจสอบ Heatmap และชิ้นงานจริง"
            )
        elif len(borderline_defects) > 0:
            preliminary = "REVIEW"
            reasons.append(f"YOLO พบจุดสงสัย {len(borderline_defects)} จุด (ความมั่นใจต่ำกว่า {int(review_band * 100)}%)")
        elif quality.get("is_blurry"):
            preliminary = "REVIEW"
            reasons.append("ภาพถ่ายไม่คมชัดพอ (Blurry) ควรถ่ายภาพใหม่")
        else:
            preliminary = "OK"
            if yolo_ready and patchcore_ready:
                reasons.append(f"ผ่านมาตรฐานทั้ง YOLO (ไม่พบตำหนิ) และ PatchCore (score={score:.2f} < {threshold:.2f})")
            elif yolo_ready:
                reasons.append("ผ่านมาตรฐานตามการตรวจจับของ YOLO (ไม่พบกรอบตำหนิ)")
            else:
                reasons.append(f"ผ่านการคัดกรอง PatchCore Anomaly Screening (score={score:.2f} < threshold={threshold:.2f})")

        # Run deterministic 10-Point Verification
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

        # Final Safety Guardrail
        final_decision = preliminary
        if final_decision == "OK":
            critical_fails = [
                v for v in verifications if v["status"] == "FAIL" and v["step_number"] in (1, 3, 4, 6, 7, 8, 9)
            ]
            contradiction_warn = any(
                v["step_number"] == 2 and v["status"] in ("WARNING", "FAIL") for v in verifications
            )
            if critical_fails:
                final_decision = "REVIEW"
                reasons.append("ปรับสถานะเป็น REVIEW โดยระบบตรวจสอบ 10 ข้อ: " + ", ".join(v["rule_name"] for v in critical_fails))
            elif contradiction_warn:
                final_decision = "REVIEW"
                reasons.append("ปรับสถานะเป็น REVIEW เนื่องจากพบความขัดแย้งระหว่างโมเดล")

        return final_decision, " | ".join(reasons), verifications


decision_engine = DecisionEngine()
