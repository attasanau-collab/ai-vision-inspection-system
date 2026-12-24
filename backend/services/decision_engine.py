"""
Unified Decision Engine (Full Python Backend Runtime).
EXACT mirror of frontend/js/decision_engine.js so Standalone Cloud Mode and Python Backend Mode
follow the exact same Multi-Model Decision Contract:
  PatchCore + AI Vision Judge + YOLO + OpenCV + 5-Metric Shape Analysis + Product Standard + 10-Point Verification.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .verification import inspection_verifier


def _fmt(v: Any, digits: int = 3) -> str:
    try:
        return f"{float(v):.{digits}f}" if v is not None else "N/A"
    except Exception:
        return "N/A"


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
        ai_judge: Optional[Dict[str, Any]] = None,
        shape_analysis: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str, List[Dict[str, Any]], Dict[str, Any]]:
        model_ready = bool(ai_result.get("model_ready", False))
        inference_error = ai_result.get("error")
        boxes = ai_result.get("boxes", ai_result.get("detections", []))
        defect_boxes = [d for d in boxes if d.get("status_tag") != "OK"]
        ok_boxes = [d for d in boxes if d.get("status_tag") == "OK"]

        yolo_ready = bool(ai_result.get("yolo_ready", False))
        pc_ready = bool(ai_result.get("patchcore_ready", False))
        pc_anomalous = bool(ai_result.get("patchcore_anomalous", False))
        pc_borderline = bool(ai_result.get("patchcore_borderline", False))
        pc_hard_ng = bool(ai_result.get("patchcore_hard_ng", False))
        pc_has_peak = bool(ai_result.get("patchcore_has_peak", True))
        score = ai_result.get("score")
        eff_thresh = ai_result.get("threshold")
        hard_thresh = ai_result.get("hard_ng_threshold") or (float(eff_thresh) * 1.25 if eff_thresh is not None else None)
        baseline = ai_result.get("baseline") or {}

        judge = ai_judge or {}
        judge_avail = bool(judge.get("available", False))
        judge_assess = str(judge.get("assessment", "UNCERTAIN")).upper()
        judge_conf = float(judge.get("confidence", 0.0) or 0.0)
        judge_defects = judge.get("defects") or []

        shape = shape_analysis or opencv_result.get("shape_completeness") or {}
        quality = opencv_result.get("quality", {})
        fg = opencv_result.get("foreground_isolation", {})

        max_allowed = int(rules.get("max_allowed_defects", {}).get("value", "0"))
        min_conf_ng = float(rules.get("min_confidence_for_ng", {}).get("value", settings.get("confidence_threshold", 0.35)))
        review_band = float(rules.get("low_confidence_review_band", {}).get("value", "0.55"))

        confirmed_yolo = [d for d in defect_boxes if float(d.get("confidence", 0.0)) >= min_conf_ng]
        borderline_yolo = [d for d in confirmed_yolo if float(d.get("confidence", 0.0)) < review_band]
        high_conf_yolo = [d for d in confirmed_yolo if float(d.get("confidence", 0.0)) >= review_band]

        reasons: List[str] = []
        recommendations: List[str] = []

        # 1. Strict NOT_VERIFIED Gate
        if inference_error:
            preliminary = "NOT_VERIFIED"
            err_msg = inference_error.get("message", str(inference_error)) if isinstance(inference_error, dict) else str(inference_error)
            reasons.append(f"ไม่สามารถยืนยันผลได้ (Inference Error): {err_msg}")
            recommendations.append("ตรวจสอบโมเดลหรือลองกดตรวจสอบอีกครั้ง")
        elif not model_ready:
            preliminary = "NOT_VERIFIED"
            reasons.append(
                ai_result.get("unready_reason")
                or "โมเดลหลักยังไม่พร้อมใช้งาน (กรุณาเทรน PatchCore หรืออัปโหลดไฟล์ YOLO .pt)"
            )
            if judge_avail:
                reasons.append(f"AI Vision Judge ประเมินเบื้องต้น: {judge_assess} ({int(judge_conf * 100)}%) แต่ไม่สามารถออกผล OK ได้หากไม่มีโมเดล CV หลัก")
            recommendations.append("ไปที่ Settings → เทรน AI และเพิ่มภาพสินค้าปกติ (OK) อย่างน้อย 3–10 มุม")

        # 2. Image Quality & Foreground Clipping Guard -> REVIEW (never blind False NOK)
        elif quality.get("is_blurry") or (judge_avail and judge.get("image_quality") == "POOR"):
            preliminary = "REVIEW"
            reasons.append(
                f"ภาพไม่คมชัดพอ (Sharpness={quality.get('sharpness_score')}) — แยกออกจากผลตำหนิ"
                if quality.get("is_blurry")
                else "AI Vision Judge ระบุว่าคุณภาพภาพต่ำ (POOR)"
            )
            recommendations.append("ถือกล้องให้นิ่งและถ่ายภาพใหม่ให้โฟกัสชัดเจน")
        elif fg.get("used") and fg.get("suspect_clip") and len(high_conf_yolo) == 0 and not (judge_avail and judge_assess == "NOK" and judge_conf >= 0.85):
            preliminary = "REVIEW"
            reasons.append("ระบบแยกพื้นหลัง (Foreground Isolation) อาจตัดขอบชิ้นงานผิดหรือรวมเงาพื้นหลังเข้าไป")
            recommendations.append("เปิดดูแท็บ FG Debug และถ่ายภาพบนพื้นหลังเรียบที่ตัดกับสีชิ้นงาน")

        # 3. Confirmed Defect / Incomplete Part -> NG (with Cross-Model Reconciliation)
        elif len(high_conf_yolo) > max_allowed:
            preliminary = "NG"
            summary_cls = ", ".join(sorted({d.get("label", d.get("class_name", "Defect")) for d in high_conf_yolo}))
            reasons.append(f"YOLO พบตำหนิยืนยัน {len(high_conf_yolo)} จุด ({summary_cls})")
            if pc_ready and pc_anomalous:
                reasons.append(f"PatchCore ยืนยันความผิดปกติ (Raw={_fmt(score)} >= {_fmt(eff_thresh)})")
            if judge_avail and judge_assess == "NOK":
                reasons.append(f"AI Vision Judge ยืนยัน: {judge.get('reasoning_summary', '')}")
        elif shape.get("checked") and shape.get("status") == "FAIL":
            if judge_avail and judge_assess == "OK" and judge.get("completeness") == "COMPLETE" and judge_conf >= 0.80 and not pc_hard_ng:
                preliminary = "REVIEW"
                reasons.append(f"Shape Analysis ตรวจพบสัดส่วนผิดปกติ ({shape.get('reason_th', '')}) แต่ AI Vision Judge เห็นว่าชิ้นงานสมบูรณ์")
                recommendations.append("ตรวจสอบแท็บ FG Debug ว่าพื้นหลังไม่ปนเข้ากรอบชิ้นงาน หรือถ่ายภาพมุมตรง")
            else:
                preliminary = "NG"
                reasons.append(shape.get("reason_th") or "ชิ้นงานไม่สมบูรณ์ตามเกณฑ์ Shape Analysis")
                if judge_avail and judge_assess == "NOK":
                    reasons.append(f"AI Vision Judge ยืนยัน: {judge.get('reasoning_summary', '')}")
        elif judge_avail and judge_assess == "NOK" and judge_conf >= 0.75 and (len(judge_defects) > 0 or judge.get("completeness") == "INCOMPLETE"):
            if not pc_ready or pc_anomalous or pc_borderline or judge_conf >= 0.86:
                preliminary = "NG"
                reasons.append(f"AI Vision Judge พบตำหนิยืนยัน ({int(judge_conf * 100)}%): {judge.get('reasoning_summary', '')}")
                if pc_ready:
                    reasons.append(f"PatchCore Raw={_fmt(score)} / Effective Th={_fmt(eff_thresh)}")
            else:
                preliminary = "REVIEW"
                reasons.append(f"AI Vision Judge พบข้อสงสัย ({judge.get('reasoning_summary', '')}) แต่ PatchCore ปกติ ({_fmt(score)} < {_fmt(eff_thresh)})")
                recommendations.append("ตรวจสอบตำแหน่งที่ AI Vision ระบุบนชิ้นงานจริงซ้ำ")
        elif pc_ready and pc_hard_ng:
            if judge_avail and judge_assess == "OK" and judge_conf >= 0.78:
                preliminary = "REVIEW"
                reasons.append(f"PatchCore พบความแตกต่างสูง (Raw={_fmt(score)} >= Hard Th {_fmt(hard_thresh)})")
                reasons.append(f"AI Vision Judge ไม่พบตำหนิที่มองเห็นได้ ({int(judge_conf * 100)}%): {judge.get('reasoning_summary', '')}")
                if quality.get("lighting_issue"):
                    reasons.append("ความสว่างภาพแตกต่างจากภาพมาตรฐาน")
                recommendations.append("ถ่ายภาพใหม่ภายใต้สภาพแสงและมุมที่ใกล้เคียงกับภาพ Reference OK")
            elif yolo_ready and len(defect_boxes) == 0:
                preliminary = "REVIEW"
                reasons.append(f"PatchCore สูงเกินเกณฑ์ ({_fmt(score)} >= {_fmt(hard_thresh)}) แต่ YOLO ไม่พบกรอบตำหนิ")
                recommendations.append("ตรวจสอบแท็บ Anomaly Heatmap และชิ้นงานจริง")
            else:
                preliminary = "NG"
                reasons.append(f"PatchCore พบความผิดปกติชัดเจนเกินเกณฑ์ Calibration (Raw={_fmt(score)} >= Hard Th {_fmt(hard_thresh)}, {baseline.get('baseline_ratio', '-')}× OK Baseline)")
        elif pc_ready and pc_anomalous:
            if judge_avail and judge_assess == "OK" and judge_conf >= 0.70:
                preliminary = "REVIEW"
                reasons.append(f"PatchCore พบความแตกต่างเล็กน้อย (Raw={_fmt(score)} vs Th {_fmt(eff_thresh)})")
                reasons.append(f"AI Vision Judge ไม่พบตำหนิที่มองเห็นได้ ({int(judge_conf * 100)}%)")
                recommendations.append("ถ่ายภาพใหม่ภายใต้สภาพแสงที่ใกล้เคียงกับภาพ Reference OK")
            elif judge_avail and judge_assess == "NOK":
                preliminary = "NG"
                reasons.append(f"PatchCore ({_fmt(score)} >= {_fmt(eff_thresh)}) และ AI Vision Judge ยืนยันตำหนิตรงกัน: {judge.get('reasoning_summary', '')}")
            elif quality.get("lighting_issue") or (shape.get("status") == "PASS" and not pc_has_peak):
                preliminary = "REVIEW"
                reasons.append(f"PatchCore อยู่ในช่วงก้ำกึ่ง (Raw={_fmt(score)} vs Th {_fmt(eff_thresh)}) โดยไม่พบจุดตำหนิชัดเจน")
                recommendations.append("ตรวจสอบชิ้นงานจริงหรือถ่ายภาพใหม่ในแสงที่สม่ำเสมอ")
            else:
                preliminary = "NG"
                reasons.append(f"PatchCore พบความผิดปกติเฉพาะจุดเกินเกณฑ์ (Raw={_fmt(score)} >= Th {_fmt(eff_thresh)}, {baseline.get('baseline_ratio', '-')}× OK Baseline)")
        elif measurement_result.get("within_tolerance") is False:
            preliminary = "NG"
            reasons.append("ขนาดชิ้นงานเกินค่าความคลาดเคลื่อนมาตรฐาน (Out of Tolerance)")

        # 4. Borderline / Uncertain -> REVIEW
        elif len(borderline_yolo) > 0:
            preliminary = "REVIEW"
            reasons.append(f"YOLO พบจุดสงสัย {len(borderline_yolo)} จุด (ความมั่นใจต่ำกว่า {int(review_band * 100)}%)")
            recommendations.append("ถ่ายภาพใกล้จุดสงสัยให้ชัดเจนขึ้นเพื่อตรวจสอบซ้ำ")
        elif pc_ready and pc_borderline and (quality.get("lighting_issue") or shape.get("status") == "WARNING" or (judge_avail and judge_assess == "UNCERTAIN")):
            preliminary = "REVIEW"
            reasons.append(f"PatchCore อยู่ในช่วงเฝ้าระวัง ({_fmt(score)} / Th {_fmt(eff_thresh)}) ร่วมกับสภาพแสง/มุมภาพต่างจากมาตรฐาน")
            recommendations.append("ถ่ายภาพใหม่ในมุมตรงและแสงสม่ำเสมอ")

        # 5. All QA Criteria Passed -> OK (NEVER treat YOLO=0 alone as OK without PatchCore or AI Vision corroboration!)
        elif yolo_ready and not pc_ready and not (judge_avail and judge_assess == "OK" and judge_conf >= 0.75):
            preliminary = "REVIEW"
            reasons.append("YOLO ไม่พบกรอบตำหนิ แต่ยังไม่มี PatchCore หรือ AI Vision Judge ยืนยัน (ห้ามถือว่าไม่พบตำหนิใน YOLO เท่ากับผ่านอัตโนมัติ)")
            recommendations.append("เทรน PatchCore จากภาพ OK ของ Product ID นี้ หรือเปิดใช้ AI Vision Judge เพื่อยืนยันร่วมกัน")
        else:
            preliminary = "OK"
            if pc_ready:
                reasons.append(f"PatchCore ผ่านเกณฑ์ Calibration (Raw={_fmt(score)} < Th {_fmt(eff_thresh)}, {baseline.get('baseline_ratio', '-')}× OK Baseline)")
            if yolo_ready:
                reasons.append("YOLO ไม่พบกรอบตำหนิ")
            if judge_avail and judge_assess == "OK":
                reasons.append(f"AI Vision Judge ยืนยันชิ้นงานสมบูรณ์ ({int(judge_conf * 100)}%)")
            if shape.get("checked") and shape.get("status") == "PASS":
                reasons.append(shape.get("reason_th", ""))

        # Run 10-Point Verification
        verifications = inspection_verifier.verify_all(
            product_info=product_info,
            product_standard=product_standard,
            ai_result=ai_result,
            opencv_result=opencv_result,
            measurement_result=measurement_result,
            preliminary_decision=preliminary,
            rules=rules,
            settings=settings,
            ai_judge=judge,
            shape_analysis=shape,
        )

        # Final Safety Guardrail
        final_decision = preliminary
        if final_decision == "OK":
            critical_fails = [v for v in verifications if v["status"] == "FAIL" and v["step_number"] in (1, 3, 4, 6, 7, 8, 9)]
            contradiction_warn = any(v["step_number"] == 2 and v["status"] in ("WARNING", "FAIL") for v in verifications)
            if critical_fails:
                final_decision = "REVIEW"
                reasons.append("ระบบตรวจสอบ 10 ข้อปรับเป็น REVIEW: " + ", ".join(v["rule_name"] for v in critical_fails))
            elif contradiction_warn:
                final_decision = "REVIEW"
                reasons.append("ระบบตรวจสอบ 10 ข้อปรับเป็น REVIEW เนื่องจากพบความขัดแย้งระหว่างโมเดล")

        model_assessments = {
            "patchcore": {
                "status": "AVAILABLE" if pc_ready else ("ERROR" if ai_result.get("patchcore_error") else "NOT_AVAILABLE"),
                "assessment": "NOT_VERIFIED" if not pc_ready else ("NOK" if (pc_hard_ng or pc_anomalous) else ("REVIEW" if pc_borderline else "OK")),
                "raw_distance": score if pc_ready else None,
                "baseline_mean": baseline.get("ok_baseline_mean"),
                "baseline_max": baseline.get("ok_baseline_max"),
                "baseline_std": baseline.get("ok_baseline_std"),
                "effective_threshold": eff_thresh if pc_ready else None,
                "hard_ng_threshold": hard_thresh if pc_ready else None,
                "baseline_ratio": baseline.get("baseline_ratio"),
                "detail": (
                    f"Raw={_fmt(score)} · Base Mean={_fmt(baseline.get('ok_baseline_mean'))} / Max={_fmt(baseline.get('ok_baseline_max'))} / Std={_fmt(baseline.get('ok_baseline_std'))} · Eff Th={_fmt(eff_thresh)}"
                    if pc_ready
                    else "ยังไม่ได้เทรน PatchCore"
                ),
            },
            "ai_vision": {
                "status": judge.get("status", "AVAILABLE" if judge_avail else "NOT_CONFIGURED"),
                "assessment": judge_assess if judge_avail else "NOT_AVAILABLE",
                "confidence": judge_conf,
                "completeness": judge.get("completeness", "UNKNOWN"),
                "image_quality": judge.get("image_quality", "UNKNOWN"),
                "defects": judge_defects,
                "reasoning_summary": judge.get("reasoning_summary", "ยังไม่ได้เชื่อมต่อ AI Vision Judge API"),
                "evidence": judge.get("evidence", []),
                "uncertainties": judge.get("uncertainties", []),
                "provider": judge.get("provider", "none"),
                "model": judge.get("model", "NOT_CONFIGURED"),
            },
            "yolo": {
                "status": "READY" if yolo_ready else ("ERROR" if ai_result.get("yolo_error") else "NOT_READY"),
                "assessment": "NOT_READY" if not yolo_ready else ("NOK" if defect_boxes else "NO_DEFECT_BOX"),
                "defect_count": len(defect_boxes),
                "ok_count": len(ok_boxes),
                "detail": f"ตรวจจับ {len(defect_boxes)} ตำหนิ (yolo_detection)" if yolo_ready else "NOT_READY (ยังไม่มี YOLO Dataset/Weights — ใช้ AI Vision ช่วย Pre-Annotation ได้ใน Training Center)",
            },
            "opencv": {
                "status": "AVAILABLE",
                "assessment": "REVIEW" if quality.get("is_blurry") else ("NOK" if shape.get("status") == "FAIL" else ("REVIEW" if shape.get("status") == "WARNING" or quality.get("lighting_issue") else "OK")),
                "sharpness": quality.get("sharpness_score"),
                "brightness": quality.get("brightness_mean"),
                "contrast": quality.get("contrast_std"),
                "is_blurry": bool(quality.get("is_blurry")),
                "lighting_issue": bool(quality.get("lighting_issue")),
                "fg_found": bool(fg.get("found")),
                "fg_suspect_clip": bool(fg.get("suspect_clip")),
                "shape_status": shape.get("status", "NOT_CALIBRATED"),
                "detail": f"Sharpness={quality.get('sharpness_score', '-')} · Brightness={quality.get('brightness_mean', '-')} · Shape={shape.get('status', '-')}",
            },
        }

        evidence_fusion = {
            "fusion_policy": "NO_CONFIDENCE_AVERAGING_STRICT_EVIDENCE_RULES",
            "ai_vision_evidence": model_assessments["ai_vision"],
            "yolo_evidence": {**model_assessments["yolo"], "zero_boxes_is_not_auto_pass": True},
            "patchcore_evidence": model_assessments["patchcore"],
            "opencv_evidence": model_assessments["opencv"],
            "metrology_evidence": {
                "calibrated": bool(measurement_result.get("calibrated", False)),
                "defect_only_mode": bool(measurement_result.get("defect_only_mode", True)),
                "within_tolerance": measurement_result.get("within_tolerance"),
                "width_mm": measurement_result.get("width_mm"),
                "height_mm": measurement_result.get("height_mm"),
                "tolerance_mm": measurement_result.get("tolerance_mm"),
            },
            "product_qa_criteria": {
                "product_id": product_info.get("product_id") or "GENERAL",
                "product_category": (product_standard or {}).get("product_category", "GENERAL"),
                "max_allowed_defects": max_allowed,
                "critical_zones_count": len((product_standard or {}).get("critical_zones") or []),
                "defect_criteria": (product_standard or {}).get("defect_criteria") or [],
            },
        }

        extra = {
            "reasons": [r for r in reasons if r],
            "recommendations": recommendations,
            "model_assessments": model_assessments,
            "evidence_fusion": evidence_fusion,
        }
        return final_decision, " | ".join(r for r in reasons if r), verifications, extra


decision_engine = DecisionEngine()
