/**
 * Unified Decision Engine & 10-Point Verification (Standalone Cloud Runtime).
 * EXACT mirror of backend/services/decision_engine.py + verification.py.
 *
 * Single Decision Contract across BOTH Standalone Cloud Mode & Full Python Backend Mode:
 *   - Allowed Decisions: OK | NG | REVIEW | NOT_VERIFIED
 *   - Combines: PatchCore + AI Vision Judge + YOLO + OpenCV + 5-Metric Shape Analysis + Product Standard + 10-Point Verification
 *   - Never lets AI Vision Judge alone force OK without a ready CV model.
 *   - Never turns borderline PatchCore distance or blurry/lighting-shifted images into blind False NOK.
 *   - Reports YOLO explicitly as NOT_AVAILABLE when no .pt model is loaded (never PASS).
 */

window.QCDecisionEngine = (() => {
  function fmtNum(v, digits = 3) {
    return v != null && Number.isFinite(Number(v)) ? Number(v).toFixed(digits) : "N/A";
  }

  function verifyAll({
    productInfo,
    productStandard,
    patchcore,
    aiJudge,
    yolo,
    opencv,
    shape,
    measurement,
    preliminaryDecision,
  }) {
    const results = [];
    const pushItem = (step, key, name, nameTh, status, detail, evidence = []) => {
      results.push({
        step_number: step,
        rule_key: key,
        rule_name: name,
        rule_name_th: nameTh,
        status,
        detail,
        evidence,
      });
    };

    const pcReady = Boolean(patchcore?.ready);
    const yoloReady = Boolean(yolo?.ready);
    const modelReady = pcReady || yoloReady;
    const infError = patchcore?.error || yolo?.error || null;
    const quality = opencv?.quality || {};
    const fg = opencv?.foreground_isolation || {};
    const judgeAvail = Boolean(aiJudge?.available);
    const judgeAssess = String(aiJudge?.assessment || "UNCERTAIN").toUpperCase();
    const judgeConf = Number(aiJudge?.confidence || 0);
    const base = patchcore?.baseline || {};
    const defectBoxes = yolo?.defect_boxes || [];

    // 1. Fact Checking
    if (infError) {
      pushItem(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "FAIL", `การประมวลผลโมเดลล้มเหลว: ${infError.message || infError}`);
    } else if (!modelReady) {
      pushItem(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "NOT VERIFIED", patchcore?.unready_reason || "ยังไม่มีโมเดล CV หลักพร้อมใช้งาน — ห้ามออกผล OK");
    } else if (quality.is_blurry || quality.lighting_issue) {
      const issues = [];
      if (quality.is_blurry) issues.push(`ภาพเบลอ (Sharpness=${quality.sharpness_score})`);
      if (quality.lighting_issue) issues.push(`แสงผิดปกติ (Brightness=${quality.brightness_mean})`);
      pushItem(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "WARNING", `คุณภาพภาพอาจกระทบความแม่นยำ: ${issues.join(", ")}`, issues);
    } else {
      const ev = [`ภาพจริง ${opencv.image_width || 0}×${opencv.image_height || 0}px`];
      if (pcReady) ev.push(`PatchCore Raw L2=${fmtNum(patchcore.score)} / Effective Th=${fmtNum(patchcore.effective_threshold)}`);
      if (judgeAvail) ev.push(`AI Vision Judge=${judgeAssess} (${Math.round(judgeConf * 100)}%)`);
      ev.push(`YOLO=${yoloReady ? `${defectBoxes.length} defects` : "NOT_AVAILABLE"}`);
      pushItem(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "PASS", `ยืนยันข้อมูลจริงจากทุกโมเดล: ${ev.join(" · ")}`, ev);
    }

    // 2. Contradiction Detection (Cross-model check: PatchCore vs AI Vision Judge vs YOLO vs Shape)
    if (infError || !modelReady) {
      pushItem(2, "contradiction_detection", "Contradiction Detection", "ตรวจหาข้อมูลขัดแย้ง", "NOT VERIFIED", "ไม่สามารถตรวจความขัดแย้งระหว่างโมเดลได้เนื่องจากโมเดลหลักไม่พร้อม");
    } else {
      const conflicts = [];
      if (pcReady && judgeAvail) {
        if (patchcore.is_anomalous && judgeAssess === "OK" && judgeConf >= 0.70) {
          conflicts.push(`PatchCore พบความแตกต่าง (${fmtNum(patchcore.score)} vs ${fmtNum(patchcore.effective_threshold)}) แต่ AI Vision Judge ประเมิน OK (${Math.round(judgeConf * 100)}%)`);
        } else if (!patchcore.is_anomalous && !patchcore.is_borderline && judgeAssess === "NOK" && judgeConf >= 0.70) {
          conflicts.push(`PatchCore อยู่ในเกณฑ์ปกติ (${fmtNum(patchcore.score)} < ${fmtNum(patchcore.effective_threshold)}) แต่ AI Vision Judge พบตำหนิ (${Math.round(judgeConf * 100)}%)`);
        }
      }
      if (shape?.status === "FAIL" && judgeAvail && judgeAssess === "OK" && aiJudge?.completeness === "COMPLETE" && judgeConf >= 0.80) {
        conflicts.push(`Shape Analysis ระบุไม่สมบูรณ์ (${shape.reason_th}) แต่ AI Vision Judge เห็นว่าสมบูรณ์ (COMPLETE)`);
      }
      if (yoloReady && pcReady) {
        if (defectBoxes.length === 0 && patchcore.is_hard_ng) conflicts.push("PatchCore สูงเกิน Hard Threshold แต่ YOLO ไม่พบกรอบตำหนิ");
        if (defectBoxes.length > 0 && !patchcore.is_anomalous) conflicts.push(`YOLO พบตำหนิ ${defectBoxes.length} จุด แต่ PatchCore ปกติ`);
      }
      if (conflicts.length) {
        pushItem(2, "contradiction_detection", "Contradiction Detection", "ตรวจหาข้อมูลขัดแย้ง", "WARNING", `พบความเห็นต่างระหว่างโมเดล: ${conflicts.join("; ")}`, conflicts);
      } else {
        pushItem(2, "contradiction_detection", "Contradiction Detection", "ตรวจหาข้อมูลขัดแย้ง", "PASS", "ผลประเมินจาก PatchCore, AI Vision Judge, Shape และ OpenCV สอดคล้องกัน");
      }
    }

    // 3. Logic Error Detection
    const logicErrors = [];
    if (preliminaryDecision === "OK" && (!modelReady || infError)) {
      logicErrors.push("ห้ามตัดสิน OK เมื่อโมเดลหลักไม่พร้อมหรือเกิดข้อผิดพลาด");
    }
    if (preliminaryDecision === "OK" && (defectBoxes.length > 0 || patchcore?.is_hard_ng)) {
      logicErrors.push("ห้ามตัดสิน OK เมื่อพบตำหนิยืนยันหรือค่า Distance เกิน Hard Threshold");
    }
    if (preliminaryDecision === "OK" && measurement?.within_tolerance === false) {
      logicErrors.push("ห้ามตัดสิน OK เมื่อขนาดเกินเกณฑ์ Tolerance");
    }
    if (logicErrors.length) {
      pushItem(3, "logic_error_detection", "Logic Error Detection", "ตรวจความสมเหตุสมผล", "FAIL", `พบข้อผิดพลาดเชิงตรรกะ: ${logicErrors.join("; ")}`, logicErrors);
    } else {
      pushItem(3, "logic_error_detection", "Logic Error Detection", "ตรวจความสมเหตุสมผล", "PASS", `ตรรกะการตัดสิน (${preliminaryDecision}) เป็นไปตาม Unified Decision Contract`);
    }

    // 4. Calculation Verification (Unclamped Raw Distance + Baseline + Shape 5 Metrics)
    if (infError || !modelReady) {
      pushItem(4, "calculation_verification", "Calculation Verification", "ตรวจตัวเลขและการคำนวณ", "NOT VERIFIED", "ไม่มีค่า Distance / Baseline จากโมเดลหลัก");
    } else {
      const calcEv = [];
      if (pcReady) {
        calcEv.push(`Raw=${fmtNum(patchcore.score)}, Mean=${fmtNum(base.ok_baseline_mean)}, Max=${fmtNum(base.ok_baseline_max)}, Std=${fmtNum(base.ok_baseline_std)}, EffTh=${fmtNum(patchcore.effective_threshold)}`);
      }
      if (shape?.checked) {
        calcEv.push(`Shape 5-Metric: AR=${shape.test_ar}, Fill=${shape.test_fill}, Sim=${shape.shape_similarity}, Orient=${shape.orientation_deg}°`);
      }
      const status4 = shape?.status === "FAIL" ? "FAIL" : shape?.status === "WARNING" ? "WARNING" : "PASS";
      pushItem(4, "calculation_verification", "Calculation Verification", "ตรวจตัวเลขและการคำนวณ", status4, calcEv.join(" | "), calcEv);
    }

    // 5. Missing Information
    const missing = [];
    if (!String(productInfo?.product_id || "").trim()) missing.push("Product ID");
    if (!String(productInfo?.product_name || "").trim()) missing.push("Product Name");
    if (!judgeAvail) missing.push("AI Vision Judge API Key (Server Env)");
    if (missing.length) {
      pushItem(5, "missing_information", "Missing Information", "ตรวจข้อมูลที่ขาดหาย", "WARNING", `ข้อมูลหรือโมดูลเสริมที่ยังไม่ได้ระบุ: ${missing.join(", ")}`, missing);
    } else {
      pushItem(5, "missing_information", "Missing Information", "ตรวจข้อมูลที่ขาดหาย", "PASS", "ข้อมูลชิ้นงานและโมดูลตรวจสอบครบถ้วน");
    }

    // 6. Consistency Checking (Product Standard & Role Separation)
    const incons = [];
    if (productStandard) {
      if (productInfo?.part_number && productStandard.part_number && productInfo.part_number.trim().toLowerCase() !== productStandard.part_number.trim().toLowerCase()) {
        incons.push(`Part Number ไม่ตรงมาตรฐาน (${productInfo.part_number} vs ${productStandard.part_number})`);
      }
    }
    if (incons.length) {
      pushItem(6, "consistency_checking", "Consistency Checking", "ตรวจความสอดคล้อง", "WARNING", incons.join("; "), incons);
    } else {
      pushItem(6, "consistency_checking", "Consistency Checking", "ตรวจความสอดคล้อง", "PASS", `บทบาทโมเดลถูกต้อง: PatchCore (Raw Distance), AI Judge (${judgeAvail ? aiJudge.provider : "N/A"}), YOLO (${yoloReady ? "AVAILABLE" : "NOT_AVAILABLE"}), OpenCV`);
    }

    // 7. Risk Assessment
    const highRiskDefect = (aiJudge?.defects || []).some((d) => d.severity === "HIGH" || ["CRACK", "TEAR", "MISSING_PART", "INCOMPLETE"].includes(d.type));
    if (infError || !modelReady) {
      pushItem(7, "risk_assessment", "Risk Assessment", "ประเมินความเสี่ยง", "FAIL", "ความเสี่ยงสูง: โมเดลหลักไม่พร้อมหรือไม่สามารถยืนยันผลได้");
    } else if (preliminaryDecision === "NG" || highRiskDefect) {
      pushItem(7, "risk_assessment", "Risk Assessment", "ประเมินความเสี่ยง", highRiskDefect ? "FAIL" : "WARNING", highRiskDefect ? "ความเสี่ยงวิกฤต: พบตำหนิระดับสูงหรือชิ้นงานไม่สมบูรณ์" : "ความเสี่ยงระดับกลาง: พบความผิดปกติที่ต้องคัดแยกตรวจสอบ");
    } else if (preliminaryDecision === "REVIEW") {
      pushItem(7, "risk_assessment", "Risk Assessment", "ประเมินความเสี่ยง", "WARNING", "ความเสี่ยงระดับเฝ้าระวัง: ผลก้ำกึ่งหรือสภาพภาพไม่สมบูรณ์ แนะนำให้ตรวจซ้ำ");
    } else {
      pushItem(7, "risk_assessment", "Risk Assessment", "ประเมินความเสี่ยง", "PASS", "ระดับความเสี่ยงต่ำ: ชิ้นงานสมบูรณ์และอยู่ในเกณฑ์มาตรฐาน");
    }

    // 8. Output Verification
    const validDecisions = new Set(["OK", "NG", "REVIEW", "NOT_VERIFIED"]);
    if (!validDecisions.has(preliminaryDecision) || ((!modelReady || infError) && preliminaryDecision === "OK")) {
      pushItem(8, "output_verification", "Output Verification", "ตรวจผลลัพธ์ตามมาตรฐาน QA", "FAIL", "ผลลัพธ์ฝ่าฝืน Unified Decision Contract");
    } else {
      pushItem(8, "output_verification", "Output Verification", "ตรวจผลลัพธ์ตามมาตรฐาน QA", "PASS", `Contract ถูกต้อง (Decision=${preliminaryDecision}, YOLO=${yoloReady ? "AVAILABLE" : "NOT_AVAILABLE"})`);
    }

    // 9. Critical Review
    const critiques = [];
    if (infError) critiques.push(`Inference Error: ${infError.message || infError}`);
    else if (!modelReady) critiques.push("ยังไม่มีโมเดล CV หลักที่ผ่านการเทรน");
    if (fg.used && (!fg.found || fg.suspect_clip)) critiques.push("Foreground Isolation อาจจับขอบชิ้นงานไม่สมบูรณ์ — ตรวจสอบแท็บ FG Debug");
    if (quality.is_blurry) critiques.push("ภาพเบลออาจทำให้พลาดตำหนิขนาดเล็ก");
    if (quality.lighting_issue) critiques.push("ความสว่างภาพต่างจากปกติ อาจทำให้ PatchCore Distance สูงขึ้น");
    if (pcReady && Number(base.ok_count || 0) < 4) critiques.push(`ภาพ OK ใน Memory Bank มีน้อย (${base.ok_count || 0} รูป) แนะนำเพิ่มเป็น 5–10 มุม/สภาพแสงเพื่อลด False NOK`);

    if (infError || !modelReady) {
      pushItem(9, "critical_review", "Critical Review", "ตรวจสอบเชิงวิพากษ์", "FAIL", critiques.join("; "), critiques);
    } else if (critiques.length) {
      pushItem(9, "critical_review", "Critical Review", "ตรวจสอบเชิงวิพากษ์", "WARNING", critiques.join("; "), critiques);
    } else {
      pushItem(9, "critical_review", "Critical Review", "ตรวจสอบเชิงวิพากษ์", "PASS", "ไม่พบจุดอ่อนสำคัญจากการตรวจสอบเชิงวิพากษ์");
    }

    // 10. Final Re-Inspection
    const failSteps = results.filter((r) => r.status === "FAIL").map((r) => r.step_number);
    const warnSteps = results.filter((r) => r.status === "WARNING").map((r) => r.step_number);
    if (infError || !modelReady) {
      pushItem(10, "final_reinspection", "Final Re-Inspection", "ตรวจซ้ำขั้นสุดท้าย", "NOT VERIFIED", "ไม่สามารถยืนยันผลได้ (NOT_VERIFIED)");
    } else if (failSteps.length && preliminaryDecision === "OK") {
      pushItem(10, "final_reinspection", "Final Re-Inspection", "ตรวจซ้ำขั้นสุดท้าย", "FAIL", `พบข้อ FAIL (${failSteps.join(", ")}) ไม่อนุญาตให้ออกผล OK`);
    } else if (failSteps.length || warnSteps.length) {
      pushItem(10, "final_reinspection", "Final Re-Inspection", "ตรวจซ้ำขั้นสุดท้าย", "WARNING", `ตรวจซ้ำครบ 9 ข้อ มีข้อสังเกตข้อ ${[...failSteps, ...warnSteps].join(", ")} (สรุปผล ${preliminaryDecision})`);
    } else {
      pushItem(10, "final_reinspection", "Final Re-Inspection", "ตรวจซ้ำขั้นสุดท้าย", "PASS", "ตรวจซ้ำครบทั้ง 9 ข้อเรียบร้อย พร้อมบันทึกและรายงานผล");
    }

    return results;
  }

  function evaluate({
    productInfo = {},
    productStandard = null,
    patchcore = {},
    aiJudge = {},
    yolo = { ready: false, status: "NOT_AVAILABLE", boxes: [], defect_boxes: [], ok_boxes: [] },
    opencv = {},
    shape = {},
    measurement = {},
    rules = {},
    settings = {},
  }) {
    const pcReady = Boolean(patchcore?.ready);
    const yoloReady = Boolean(yolo?.ready);
    const modelReady = pcReady || yoloReady;
    const infError = patchcore?.error || yolo?.error || null;
    const quality = opencv?.quality || {};
    const fg = opencv?.foreground_isolation || {};
    const judgeAvail = Boolean(aiJudge?.available);
    const judgeAssess = String(aiJudge?.assessment || "UNCERTAIN").toUpperCase();
    const judgeConf = Number(aiJudge?.confidence || 0);
    const base = patchcore?.baseline || {};

    const minConfNg = Number(rules?.min_confidence_for_ng?.value || settings?.confidence_threshold || 0.35);
    const reviewBand = Number(rules?.low_confidence_review_band?.value || 0.55);
    const maxAllowed = Number(rules?.max_allowed_defects?.value || 0);
    const defectBoxes = yolo?.defect_boxes || [];
    const highConfYolo = defectBoxes.filter((d) => Number(d.confidence || 0) >= reviewBand);
    const borderlineYolo = defectBoxes.filter((d) => Number(d.confidence || 0) >= minConfNg && Number(d.confidence || 0) < reviewBand);

    const reasons = [];
    const recommendations = [];
    let preliminary = "NOT_VERIFIED";

    // 1. Strict NOT_VERIFIED Gate
    if (infError) {
      preliminary = "NOT_VERIFIED";
      reasons.push(`ไม่สามารถยืนยันผลได้ (Inference Error): ${infError.message || infError}`);
      recommendations.push("ตรวจสอบโมเดลหรือลองกดตรวจสอบอีกครั้ง");
    } else if (!modelReady) {
      preliminary = "NOT_VERIFIED";
      reasons.push(patchcore?.unready_reason || "โมเดลหลักยังไม่พร้อมใช้งาน (กรุณาเทรน PatchCore หรืออัปโหลดไฟล์ YOLO .pt)");
      if (judgeAvail) {
        reasons.push(`AI Vision Judge ประเมินเบื้องต้น: ${judgeAssess} (${Math.round(judgeConf * 100)}%) แต่ไม่สามารถออกผล OK ได้หากไม่มีโมเดล CV หลัก`);
      }
      recommendations.push("ไปที่ Settings → เทรน AI และเพิ่มภาพสินค้าปกติ (OK) อย่างน้อย 3–10 มุม");
    }
    // 2. Image Quality & Foreground Clipping Guard -> REVIEW (NEVER blind False NOK!)
    else if (quality.is_blurry || (judgeAvail && aiJudge.image_quality === "POOR")) {
      preliminary = "REVIEW";
      reasons.push(quality.is_blurry ? `ภาพไม่คมชัดพอ (Sharpness=${quality.sharpness_score}) — แยกออกจากผลตำหนิ` : "AI Vision Judge ระบุว่าคุณภาพภาพต่ำ (POOR)");
      recommendations.push("ถือกล้องให้นิ่งและถ่ายภาพใหม่ให้โฟกัสชัดเจน");
    } else if (fg.used && fg.suspect_clip && highConfYolo.length === 0 && !(judgeAvail && judgeAssess === "NOK" && judgeConf >= 0.85)) {
      preliminary = "REVIEW";
      reasons.push("ระบบแยกพื้นหลัง (Foreground Isolation) อาจตัดขอบชิ้นงานผิดหรือรวมเงาพื้นหลังเข้าไป");
      recommendations.push("เปิดดูแท็บ FG Debug และถ่ายภาพบนพื้นหลังเรียบที่ตัดกับสีชิ้นงาน");
    }
    // 3. Confirmed Defect / Incomplete Part -> NG (with Cross-Model Reconciliation!)
    else if (highConfYolo.length > maxAllowed) {
      preliminary = "NG";
      const clsNames = [...new Set(highConfYolo.map((d) => d.label || d.class_name || "Defect"))].join(", ");
      reasons.push(`YOLO พบตำหนิยืนยัน ${highConfYolo.length} จุด (${clsNames})`);
      if (pcReady && patchcore.is_anomalous) reasons.push(`PatchCore ยืนยันความผิดปกติ (Raw L2=${fmtNum(patchcore.score)} >= ${fmtNum(patchcore.effective_threshold)})`);
      if (judgeAvail && judgeAssess === "NOK") reasons.push(`AI Vision Judge ยืนยัน: ${aiJudge.reasoning_summary}`);
    } else if (shape?.checked && shape.status === "FAIL") {
      if (judgeAvail && judgeAssess === "OK" && aiJudge.completeness === "COMPLETE" && judgeConf >= 0.80 && !patchcore.is_hard_ng) {
        preliminary = "REVIEW";
        reasons.push(`Shape Analysis ตรวจพบสัดส่วนผิดปกติ (${shape.reason_th}) แต่ AI Vision Judge เห็นว่าชิ้นงานสมบูรณ์`);
        recommendations.push("ตรวจสอบแท็บ FG Debug ว่าพื้นหลังไม่ปนเข้ากรอบชิ้นงาน หรือถ่ายภาพมุมตรง");
      } else {
        preliminary = "NG";
        reasons.push(shape.reason_th);
        if (judgeAvail && judgeAssess === "NOK") reasons.push(`AI Vision Judge ยืนยัน: ${aiJudge.reasoning_summary}`);
      }
    } else if (judgeAvail && judgeAssess === "NOK" && judgeConf >= 0.75 && ((aiJudge.defects || []).length > 0 || aiJudge.completeness === "INCOMPLETE")) {
      if (!pcReady || patchcore.is_anomalous || patchcore.is_borderline || judgeConf >= 0.86) {
        preliminary = "NG";
        reasons.push(`AI Vision Judge พบตำหนิยืนยัน (${Math.round(judgeConf * 100)}%): ${aiJudge.reasoning_summary}`);
        if (pcReady) reasons.push(`PatchCore Raw L2=${fmtNum(patchcore.score)} / Effective Th=${fmtNum(patchcore.effective_threshold)}`);
      } else {
        preliminary = "REVIEW";
        reasons.push(`AI Vision Judge พบข้อสงสัย (${aiJudge.reasoning_summary}) แต่ PatchCore อยู่ในเกณฑ์ปกติ (${fmtNum(patchcore.score)} < ${fmtNum(patchcore.effective_threshold)})`);
        recommendations.push("ตรวจสอบตำแหน่งที่ AI Vision ระบุบนชิ้นงานจริงซ้ำ");
      }
    } else if (pcReady && patchcore.is_hard_ng) {
      if (judgeAvail && judgeAssess === "OK" && judgeConf >= 0.78) {
        preliminary = "REVIEW";
        reasons.push(`PatchCore พบความแตกต่างสูง (Raw L2=${fmtNum(patchcore.score)} >= Hard Th ${fmtNum(patchcore.hard_ng_threshold)})`);
        reasons.push(`AI Vision Judge ไม่พบตำหนิที่มองเห็นได้ (${Math.round(judgeConf * 100)}%): ${aiJudge.reasoning_summary}`);
        if (quality.lighting_issue) reasons.push("ความสว่างภาพแตกต่างจากภาพมาตรฐาน");
        recommendations.push("ถ่ายภาพใหม่ภายใต้สภาพแสงและมุมที่ใกล้เคียงกับภาพ Reference OK หรือเพิ่มภาพมุมนี้เข้าชุดเทรน OK");
      } else if (yoloReady && defectBoxes.length === 0) {
        preliminary = "REVIEW";
        reasons.push(`PatchCore สูงเกินเกณฑ์ (${fmtNum(patchcore.score)} >= ${fmtNum(patchcore.hard_ng_threshold)}) แต่ YOLO ไม่พบกรอบตำหนิ`);
        recommendations.push("ตรวจสอบแท็บ Anomaly Heatmap และชิ้นงานจริง");
      } else {
        preliminary = "NG";
        reasons.push(`PatchCore พบความผิดปกติชัดเจนเกินเกณฑ์ Calibration (Raw L2=${fmtNum(patchcore.score)} >= Hard Th ${fmtNum(patchcore.hard_ng_threshold)}, ${base.baseline_ratio || "-"}× OK Baseline Max)`);
      }
    } else if (pcReady && patchcore.is_anomalous) {
      // Moderate / borderline anomaly band [effective_threshold, hard_ng_threshold)
      if (judgeAvail && judgeAssess === "OK" && judgeConf >= 0.70) {
        preliminary = "REVIEW";
        reasons.push(`PatchCore พบความแตกต่างเล็กน้อย (Raw L2=${fmtNum(patchcore.score)} vs Th ${fmtNum(patchcore.effective_threshold)})`);
        reasons.push(`AI Vision Judge ไม่พบตำหนิที่มองเห็นได้ (${Math.round(judgeConf * 100)}%)`);
        recommendations.push("ถ่ายภาพใหม่ภายใต้สภาพแสงที่ใกล้เคียงกับภาพ Reference OK");
      } else if (judgeAvail && judgeAssess === "NOK") {
        preliminary = "NG";
        reasons.push(`PatchCore (${fmtNum(patchcore.score)} >= ${fmtNum(patchcore.effective_threshold)}) และ AI Vision Judge ยืนยันตำหนิตรงกัน: ${aiJudge.reasoning_summary}`);
      } else if (quality.lighting_issue || (shape?.status === "PASS" && !patchcore.has_localized_peak)) {
        preliminary = "REVIEW";
        reasons.push(`PatchCore อยู่ในช่วงก้ำกึ่ง (Raw L2=${fmtNum(patchcore.score)} vs Th ${fmtNum(patchcore.effective_threshold)}) โดยไม่พบจุดตำหนิชัดเจน`);
        recommendations.push("ตรวจสอบชิ้นงานจริงหรือถ่ายภาพใหม่ในแสงที่สม่ำเสมอ");
      } else {
        preliminary = "NG";
        reasons.push(`PatchCore พบความผิดปกติเฉพาะจุดเกินเกณฑ์ (Raw L2=${fmtNum(patchcore.score)} >= Th ${fmtNum(patchcore.effective_threshold)}, ${base.baseline_ratio || "-"}× OK Baseline)`);
      }
    } else if (measurement?.within_tolerance === false) {
      preliminary = "NG";
      reasons.push("ขนาดชิ้นงานเกินค่าความคลาดเคลื่อนมาตรฐาน (Out of Tolerance)");
    }
    // 4. Borderline / Uncertain -> REVIEW
    else if (borderlineYolo.length > 0) {
      preliminary = "REVIEW";
      reasons.push(`YOLO พบจุดสงสัย ${borderlineYolo.length} จุด (ความมั่นใจต่ำกว่า ${Math.round(reviewBand * 100)}%)`);
      recommendations.push("ถ่ายภาพใกล้จุดสงสัยให้ชัดเจนขึ้นเพื่อตรวจสอบซ้ำ");
    } else if (pcReady && patchcore.is_borderline && (quality.lighting_issue || shape?.status === "WARNING" || (judgeAvail && judgeAssess === "UNCERTAIN"))) {
      preliminary = "REVIEW";
      reasons.push(`PatchCore อยู่ในช่วงเฝ้าระวัง (${fmtNum(patchcore.score)} / Th ${fmtNum(patchcore.effective_threshold)}) ร่วมกับสภาพแสง/มุมภาพต่างจากมาตรฐาน`);
      recommendations.push("ถ่ายภาพใหม่ในมุมตรงและแสงสม่ำเสมอ");
    } else if (judgeAvail && judgeAssess === "UNCERTAIN" && judgeConf === 0 && (aiJudge.uncertainties || []).length > 0 && pcReady && patchcore.is_borderline) {
      preliminary = "REVIEW";
      reasons.push(`AI Vision Judge ไม่มั่นใจ: ${(aiJudge.uncertainties || []).join(", ")}`);
      recommendations.push("ถ่ายภาพใหม่ให้เห็นรายละเอียดชิ้นงานชัดเจน");
    }
    // 5. All QA Criteria Passed -> OK (NEVER treat YOLO=0 alone as OK without PatchCore or AI Vision corroboration!)
    else if (yoloReady && !pcReady && !(judgeAvail && judgeAssess === "OK" && judgeConf >= 0.75)) {
      preliminary = "REVIEW";
      reasons.push("YOLO ไม่พบกรอบตำหนิ แต่ยังไม่มี PatchCore หรือ AI Vision Judge ยืนยัน (ห้ามถือว่าไม่พบตำหนิใน YOLO เท่ากับผ่านอัตโนมัติ)");
      recommendations.push("เทรน PatchCore จากภาพ OK ของ Product ID นี้ หรือเปิดใช้ AI Vision Judge เพื่อยืนยันร่วมกัน");
    } else {
      preliminary = "OK";
      if (pcReady) {
        reasons.push(`PatchCore ผ่านเกณฑ์ Calibration (Raw L2=${fmtNum(patchcore.score)} < Th ${fmtNum(patchcore.effective_threshold)}, ${base.baseline_ratio || "-"}× OK Baseline)`);
      }
      if (judgeAvail && judgeAssess === "OK") {
        reasons.push(`AI Vision Judge ยืนยันชิ้นงานสมบูรณ์ (${Math.round(judgeConf * 100)}%)`);
      }
      if (shape?.checked && shape.status === "PASS") {
        reasons.push(shape.reason_th);
      }
    }

    const verifications = verifyAll({
      productInfo,
      productStandard,
      patchcore,
      aiJudge,
      yolo,
      opencv,
      shape,
      measurement,
      preliminaryDecision: preliminary,
    });

    // Final Safety Guardrail from 10-Point Verification
    let finalDecision = preliminary;
    if (finalDecision === "OK") {
      const critFails = verifications.filter((v) => v.status === "FAIL" && [1, 3, 4, 6, 7, 8, 9].includes(v.step_number));
      const contraWarn = verifications.some((v) => v.step_number === 2 && (v.status === "WARNING" || v.status === "FAIL"));
      if (critFails.length) {
        finalDecision = "REVIEW";
        reasons.push(`ระบบตรวจสอบ 10 ข้อปรับเป็น REVIEW (${critFails.map((v) => v.rule_name).join(", ")})`);
      } else if (contraWarn) {
        finalDecision = "REVIEW";
        reasons.push("ระบบตรวจสอบ 10 ข้อปรับเป็น REVIEW เนื่องจากพบความขัดแย้งระหว่างโมเดล");
      }
    }

    const modelAssessments = {
      patchcore: {
        status: pcReady ? "AVAILABLE" : patchcore?.error ? "ERROR" : "NOT_AVAILABLE",
        assessment: !pcReady ? "NOT_VERIFIED" : patchcore.is_hard_ng || patchcore.is_anomalous ? "NOK" : patchcore.is_borderline ? "REVIEW" : "OK",
        raw_distance: patchcore?.score ?? null,
        baseline_mean: base.ok_baseline_mean ?? null,
        baseline_max: base.ok_baseline_max ?? null,
        baseline_std: base.ok_baseline_std ?? null,
        effective_threshold: patchcore?.effective_threshold ?? null,
        hard_ng_threshold: patchcore?.hard_ng_threshold ?? null,
        baseline_ratio: base.baseline_ratio ?? null,
        detail: pcReady
          ? `Raw L2=${fmtNum(patchcore.score)} · Base Mean=${fmtNum(base.ok_baseline_mean)} / Max=${fmtNum(base.ok_baseline_max)} / Std=${fmtNum(base.ok_baseline_std)} · Eff Th=${fmtNum(patchcore.effective_threshold)}`
          : patchcore?.unready_reason || "ยังไม่ได้เทรน PatchCore",
      },
      ai_vision: {
        status: aiJudge?.status || (judgeAvail ? "AVAILABLE" : "NOT_CONFIGURED"),
        assessment: judgeAvail ? judgeAssess : "NOT_AVAILABLE",
        confidence: judgeConf,
        completeness: aiJudge?.completeness || "UNKNOWN",
        image_quality: aiJudge?.image_quality || "UNKNOWN",
        defects: aiJudge?.defects || [],
        reasoning_summary: aiJudge?.reasoning_summary || "ยังไม่ได้เชื่อมต่อ AI Vision Judge API",
        evidence: aiJudge?.evidence || [],
        uncertainties: aiJudge?.uncertainties || [],
        provider: aiJudge?.provider || "none",
        model: aiJudge?.model || "NOT_CONFIGURED",
      },
      yolo: {
        status: yoloReady ? "READY" : yolo?.error ? "ERROR" : "NOT_READY",
        assessment: !yoloReady ? "NOT_READY" : defectBoxes.length > 0 ? "NOK" : "NO_DEFECT_BOX",
        defect_count: defectBoxes.length,
        ok_count: (yolo?.ok_boxes || []).length,
        detail: yoloReady ? `ตรวจจับ ${defectBoxes.length} ตำหนิ (yolo_detection)` : "NOT_READY (ยังไม่มี YOLO Dataset/Weights — ใช้ AI Vision ช่วย Pre-Annotation ได้ใน Training Center)",
      },
      opencv: {
        status: "AVAILABLE",
        assessment: quality.is_blurry ? "REVIEW" : shape?.status === "FAIL" ? "NOK" : shape?.status === "WARNING" || quality.lighting_issue ? "REVIEW" : "OK",
        sharpness: quality.sharpness_score ?? null,
        brightness: quality.brightness_mean ?? null,
        contrast: quality.contrast_std ?? null,
        is_blurry: Boolean(quality.is_blurry),
        lighting_issue: Boolean(quality.lighting_issue),
        fg_found: Boolean(fg.found),
        fg_suspect_clip: Boolean(fg.suspect_clip),
        shape_status: shape?.status || "NOT_CALIBRATED",
        detail: `Sharpness=${quality.sharpness_score ?? "-"} · Brightness=${quality.brightness_mean ?? "-"} · Shape=${shape?.status || "-"}`,
      },
    };

    const evidenceFusion = {
      fusion_policy: "NO_CONFIDENCE_AVERAGING_STRICT_EVIDENCE_RULES",
      ai_vision_evidence: modelAssessments.ai_vision,
      yolo_evidence: { ...modelAssessments.yolo, zero_boxes_is_not_auto_pass: true },
      patchcore_evidence: modelAssessments.patchcore,
      opencv_evidence: modelAssessments.opencv,
      metrology_evidence: {
        calibrated: Boolean(measurement?.calibrated),
        defect_only_mode: Boolean(measurement?.defect_only_mode),
        within_tolerance: measurement?.within_tolerance ?? null,
        width_mm: measurement?.width_mm ?? null,
        height_mm: measurement?.height_mm ?? null,
        tolerance_mm: measurement?.tolerance_mm ?? null,
      },
      product_qa_criteria: {
        product_id: productInfo?.product_id || "GENERAL",
        product_category: productStandard?.product_category || "GENERAL",
        max_allowed_defects: maxAllowed,
        critical_zones_count: Array.isArray(productStandard?.critical_zones) ? productStandard.critical_zones.length : 0,
        defect_criteria: productStandard?.defect_criteria || [],
      },
    };

    return {
      decision: finalDecision,
      decision_reason: reasons.join(" | "),
      reasons,
      recommendations,
      verifications,
      model_assessments: modelAssessments,
      evidence_fusion: evidenceFusion,
    };
  }

  return {
    evaluate,
    verifyAll,
  };
})();
