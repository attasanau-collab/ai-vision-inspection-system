/**
 * Inspection Result Page Controller (result.html)
 */

(() => {
  let currentRecord = null;

  document.addEventListener("DOMContentLoaded", async () => {
    QCLayout.mount("result");
    const params = new URLSearchParams(window.location.search);
    const id = params.get("id");
    if (!id) {
      showError("ไม่พบรหัสการตรวจสอบ (Missing inspection id)");
      return;
    }

    bindTabs();
    await loadResult(id);
  });

  function bindTabs() {
    const switchView = (mode) => {
      document.getElementById("btn-view-annotated").classList.toggle("active", mode === "annotated");
      document.getElementById("btn-view-heatmap")?.classList.toggle("active", mode === "heatmap");
      document.getElementById("btn-view-fgdebug")?.classList.toggle("active", mode === "fgdebug");
      document.getElementById("btn-view-reference")?.classList.toggle("active", mode === "reference");
      document.getElementById("btn-view-original").classList.toggle("active", mode === "original");
      document.getElementById("res-img-annotated").classList.toggle("hidden", mode !== "annotated");
      document.getElementById("res-bbox-overlay")?.classList.toggle("hidden", mode !== "annotated");
      document.getElementById("res-img-heatmap")?.classList.toggle("hidden", mode !== "heatmap");
      document.getElementById("res-img-fgdebug")?.classList.toggle("hidden", mode !== "fgdebug");
      document.getElementById("res-reference-pane")?.classList.toggle("hidden", mode !== "reference");
      document.getElementById("res-img-original").classList.toggle("hidden", mode !== "original");
    };
    window._switchResView = switchView;
    document.getElementById("btn-view-annotated").addEventListener("click", () => switchView("annotated"));
    document.getElementById("btn-view-heatmap")?.addEventListener("click", () => switchView("heatmap"));
    document.getElementById("btn-view-fgdebug")?.addEventListener("click", () => switchView("fgdebug"));
    document.getElementById("btn-view-reference")?.addEventListener("click", () => switchView("reference"));
    document.getElementById("btn-view-original").addEventListener("click", () => switchView("original"));

    document.getElementById("btn-export-pdf").addEventListener("click", () => {
      if (!currentRecord) return;
      const base = QCApp.getBackendUrl();
      if (!base) {
        window.print();
        return;
      }
      window.open(`${base}/api/inspection/result/${encodeURIComponent(currentRecord.id)}/pdf`, "_blank");
    });

    document.getElementById("btn-sync-supabase").addEventListener("click", syncToSupabase);
    document.getElementById("btn-res-confirm-ok")?.addEventListener("click", () => applyResultDecision("OK"));
    document.getElementById("btn-res-confirm-ng")?.addEventListener("click", () => applyResultDecision("NG"));
    document.getElementById("btn-res-send-training")?.addEventListener("click", sendResultToTraining);
  }

  async function sendResultToTraining() {
    if (!currentRecord) return;
    const btn = document.getElementById("btn-res-send-training");
    if (btn) btn.disabled = true;
    try {
      if (QCApp.hasPythonBackend() && currentRecord.id && !String(currentRecord.id).startsWith("QC-") && !String(currentRecord.id).startsWith("INS-")) {
        const r = await QCApp.apiFetch(`/api/inspection/result/${encodeURIComponent(currentRecord.id)}/send-to-training`, { method: "POST" });
        QCApp.showToast(`ส่งเข้า Training Center แล้ว (PENDING_REVIEW · AI Pre-Annotations: ${r.ai_pre_annotations_count})`, "success", 4500);
      } else {
        await QCApp.cloudSubmitFeedbackSample(currentRecord);
        QCApp.showToast("ส่งเข้า Training Center แล้ว (สถานะ PENDING_REVIEW — ตรวจสอบและยืนยันได้ใน Settings)", "success", 4500);
      }
    } catch (err) {
      QCApp.showToast(`ส่งเข้า Training Center ไม่สำเร็จ: ${err.message}`, "error", 4500);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function updateResultOverrideButtons(decision) {
    const okBtn = document.getElementById("btn-res-confirm-ok");
    const ngBtn = document.getElementById("btn-res-confirm-ng");
    if (!okBtn || !ngBtn) return;
    const d = String(decision || "").toUpperCase();
    okBtn.className = `btn btn-sm ${d === "OK" ? "btn-ok" : "btn-ok-outline"}`;
    ngBtn.className = `btn btn-sm ${d === "NG" ? "btn-ng" : "btn-ng-outline"}`;
  }

  async function applyResultDecision(newDecision) {
    if (!currentRecord) return;
    const okBtn = document.getElementById("btn-res-confirm-ok");
    const ngBtn = document.getElementById("btn-res-confirm-ng");
    if (okBtn) okBtn.disabled = true;
    if (ngBtn) ngBtn.disabled = true;

    try {
      let updated = null;
      if (QCApp.hasPythonBackend() && currentRecord.id && !String(currentRecord.id).startsWith("QC-")) {
        try {
          updated = await QCApp.apiFetch(`/api/inspection/result/${encodeURIComponent(currentRecord.id)}/decision`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ decision: newDecision }),
          });
        } catch {
          // fallback to cloud update
        }
      }

      if (!updated) {
        let newAnnotatedUrl = currentRecord.annotated_image_url;
        if (window.QCBrowserVision && QCBrowserVision.renderManualVerdictImage && currentRecord.original_image_url) {
          const fgBbox =
            (currentRecord.opencv_analysis && currentRecord.opencv_analysis.fg_bbox) ||
            currentRecord.fg_bbox ||
            null;
          try {
            newAnnotatedUrl = await QCBrowserVision.renderManualVerdictImage(
              QCApp.mediaUrl(currentRecord.original_image_url),
              fgBbox,
              newDecision,
              currentRecord.score,
              currentRecord.threshold
            );
          } catch {
            // keep existing annotated image
          }
        }
        updated = await QCApp.cloudUpdateInspectionDecision(currentRecord, newDecision, {
          annotated_image_url: newAnnotatedUrl,
        });
      }

      if (updated) {
        currentRecord = updated;
        renderRecord(updated);
        QCApp.showToast(
          `อัปเดตผลเป็น ${updated.decision} และบันทึก Supabase แล้ว`,
          updated.decision === "OK" ? "success" : "error"
        );
      }
    } catch (err) {
      QCApp.showToast(`อัปเดตสถานะไม่สำเร็จ: ${err.message}`, "error", 4500);
    } finally {
      if (okBtn) okBtn.disabled = false;
      if (ngBtn) ngBtn.disabled = false;
    }
  }

  async function loadResult(id) {
    if (QCApp.hasPythonBackend()) {
      try {
        const rec = await QCApp.apiFetch(`/api/inspection/result/${encodeURIComponent(id)}`);
        currentRecord = rec;
        renderRecord(rec);
        return;
      } catch {
        // fall through to Supabase Cloud
      }
    }

    const cloudRec = await QCApp.cloudGetInspectionById(id);
    if (cloudRec) {
      currentRecord = cloudRec;
      renderRecord(cloudRec);
      return;
    }
    showError("ไม่พบผลการตรวจสอบที่เลือก");
  }

  function showError(msg) {
    document.getElementById("result-loading").classList.add("hidden");
    const box = document.getElementById("result-error");
    box.textContent = msg;
    box.classList.remove("hidden");
  }

  function renderRecord(rec) {
    document.getElementById("result-loading").classList.add("hidden");
    document.getElementById("result-content").classList.remove("hidden");

    const subEl = document.getElementById("res-code-subtitle");
    if (subEl) subEl.textContent = `${rec.inspection_code || ""} · ${QCApp.formatDateTime(rec.created_at)}`;

    const banner = document.getElementById("verdict-banner");
    banner.className = `verdict-banner ${rec.decision || "REVIEW"}`;
    document.getElementById("res-decision").textContent = rec.decision || "REVIEW";
    document.getElementById("res-reason").textContent = rec.decision_reason || "-";
    document.getElementById("res-product-badge").textContent = rec.product_id || "No Product ID";
    document.getElementById("res-date").textContent = QCApp.formatDateTime(rec.created_at);
    updateResultOverrideButtons(rec.decision);

    const modelTag = document.getElementById("res-model-tag");
    modelTag.textContent = rec.model_used || "Not Ready";
    modelTag.className = `badge ${rec.model_ready ? "badge-blue" : "badge-review"}`;

    const annImg = document.getElementById("res-img-annotated");
    const heatImg = document.getElementById("res-img-heatmap");
    const heatTab = document.getElementById("btn-view-heatmap");
    const fgImg = document.getElementById("res-img-fgdebug");
    const fgTab = document.getElementById("btn-view-fgdebug");
    const origImg = document.getElementById("res-img-original");
    if (rec.annotated_image_url) annImg.src = QCApp.mediaUrl(rec.annotated_image_url);
    if (rec.original_image_url) origImg.src = QCApp.mediaUrl(rec.original_image_url);

    // Render Clickable Bounding Box Hotspots (YOLO Detection vs AI Vision Proposal — strictly separated)
    const overlay = document.getElementById("res-bbox-overlay");
    const detail = document.getElementById("res-bbox-detail");
    if (overlay && detail) {
      overlay.innerHTML = "";
      detail.classList.add("hidden");
      const iw = Number(rec.opencv_analysis?.image_width || 1);
      const ih = Number(rec.opencv_analysis?.image_height || 1);
      const hotspots = [];
      for (const d of rec.boxes || rec.detections || []) {
        const c = d.xyxy || d.bbox;
        if (Array.isArray(c) && c.length === 4) {
          const isN = Math.max(...c) <= 1.05;
          hotspots.push({
            source: "yolo_detection",
            sourceLabel: "YOLO Detection",
            className: d.label || d.class_name || "OTHER_DEFECT",
            statusTag: d.status_tag || "NOK",
            severity: d.status_tag === "OK" ? "NONE" : "HIGH",
            description: `YOLO real detection (${Math.round((d.confidence || 0) * 100)}%)`,
            location: `px [${c.map((v) => Math.round(v)).join(", ")}]`,
            normBox: isN ? c : [c[0] / iw, c[1] / ih, c[2] / iw, c[3] / ih],
          });
        }
      }
      const props = rec.ai_vision_proposals || rec.ai_vision_judge?.defects || rec.opencv_analysis?.ai_vision_judge?.defects || [];
      for (const p of props) {
        if (Array.isArray(p.proposed_bbox) && p.proposed_bbox.length === 4) {
          hotspots.push({
            source: "ai_vision_proposal",
            sourceLabel: "AI Vision Proposal",
            className: p.type || "OTHER_DEFECT",
            statusTag: "NOK",
            severity: p.severity || "MEDIUM",
            description: p.description || "AI Vision Proposed Defect",
            location: p.location_description || "บนตัวชิ้นงาน",
            normBox: p.proposed_bbox,
          });
        }
      }
      hotspots.forEach((it) => {
        const [x1, y1, x2, y2] = it.normBox;
        const div = document.createElement("div");
        div.className = `bbox-hotspot ${it.source === "yolo_detection" ? "source-yolo" : "source-ai-proposal"} ${it.statusTag === "OK" ? "tag-ok" : ""}`;
        div.style.left = `${(x1 * 100).toFixed(2)}%`;
        div.style.top = `${(y1 * 100).toFixed(2)}%`;
        div.style.width = `${Math.max(3, (x2 - x1) * 100).toFixed(2)}%`;
        div.style.height = `${Math.max(3, (y2 - y1) * 100).toFixed(2)}%`;
        div.innerHTML = `<span class="bbox-hotspot-tag">${it.source === "yolo_detection" ? "YOLO" : "AI"} · ${QCApp.escapeHtml(it.className)}</span>`;
        div.addEventListener("click", (e) => {
          e.stopPropagation();
          overlay.querySelectorAll(".bbox-hotspot").forEach((el) => el.classList.remove("selected"));
          div.classList.add("selected");
          detail.classList.remove("hidden");
          detail.innerHTML = `
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:4px;">
              <strong>${QCApp.escapeHtml(it.className)}</strong>
              <span class="badge ${it.source === "yolo_detection" ? "badge-ng" : "badge-review"}">${QCApp.escapeHtml(it.sourceLabel)}</span>
            </div>
            <div>${QCApp.escapeHtml(it.description)}</div>
            <div class="form-hint" style="margin-top:4px;">Severity: ${QCApp.escapeHtml(it.severity)} · ${QCApp.escapeHtml(it.location)}</div>
          `;
        });
        overlay.appendChild(div);
      });
    }
    const heatUrl = rec.heatmap_url || rec.heatmap_image_url || (rec.opencv_analysis && rec.opencv_analysis.heatmap_image_url) || "";
    const fgUrl = rec.foreground_debug_url || (rec.opencv_analysis && rec.opencv_analysis.foreground_debug_url) || "";
    if (heatImg && heatTab && heatUrl) {
      heatImg.src = QCApp.mediaUrl(heatUrl);
      heatTab.classList.remove("hidden");
    }
    if (fgImg && fgTab && fgUrl) {
      fgImg.src = QCApp.mediaUrl(fgUrl);
      fgTab.classList.remove("hidden");
    }
    const refTab = document.getElementById("btn-view-reference");
    const refPane = document.getElementById("res-reference-pane");
    const refOkUrls = rec.reference_ok_urls || (rec.opencv_analysis && rec.opencv_analysis.reference_ok_urls) || [];
    const refNgUrls = rec.reference_ng_urls || (rec.opencv_analysis && rec.opencv_analysis.reference_ng_urls) || [];
    if (refTab && refPane && (refOkUrls.length || refNgUrls.length)) {
      refTab.classList.remove("hidden");
      refPane.innerHTML = `
        <div style="font-size:12px;font-weight:700;margin-bottom:8px;">Reference Images (${QCApp.escapeHtml(rec.product_id || "GENERAL")})</div>
        <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:8px;">
          ${refOkUrls.map((u, i) => `<div style="text-align:center;"><img src="${QCApp.escapeHtml(QCApp.mediaUrl(u))}" style="width:100%;height:120px;object-fit:contain;background:#1e293b;border-radius:8px;border:2px solid #16a34a;" /><div style="font-size:11px;margin-top:3px;color:#86efac;">Reference OK #${i + 1}</div></div>`).join("")}
          ${refNgUrls.map((u, i) => `<div style="text-align:center;"><img src="${QCApp.escapeHtml(QCApp.mediaUrl(u))}" style="width:100%;height:120px;object-fit:contain;background:#1e293b;border-radius:8px;border:2px solid #dc2626;" /><div style="font-size:11px;margin-top:3px;color:#fca5a5;">Reference NG #${i + 1}</div></div>`).join("")}
        </div>`;
    }
    const recBox = document.getElementById("res-recommendations-box");
    const recs = rec.recommendations || (rec.opencv_analysis && rec.opencv_analysis.recommendations) || [];
    if (recBox) {
      if (recs.length) {
        recBox.classList.remove("hidden");
        recBox.innerHTML = `<i data-lucide="lightbulb"></i><div><strong>คำแนะนำ:</strong> ${recs.map((x) => QCApp.escapeHtml(x)).join(" · ")}</div>`;
      } else {
        recBox.classList.add("hidden");
      }
    }
    const resModelsGrid = document.getElementById("res-models-grid");
    const ma = rec.model_assessments || (rec.opencv_analysis && rec.opencv_analysis.model_assessments) || null;
    if (resModelsGrid && ma) {
      const mCard = (title, badgeTxt, subTxt) => `
        <div class="kv-item" style="display:flex;flex-direction:column;gap:4px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
            <span class="kv-k" style="margin:0;">${title}</span>
            <span class="badge ${QCApp.badgeClass(badgeTxt)}">${QCApp.escapeHtml(badgeTxt)}</span>
          </div>
          <div style="font-size:12px;color:var(--text-secondary);line-height:1.4;">${QCApp.escapeHtml(subTxt || "-")}</div>
        </div>`;
      resModelsGrid.innerHTML =
        mCard("AI Vision Judge", ma.ai_vision?.assessment || "NOT_AVAILABLE", ma.ai_vision?.reasoning_summary) +
        mCard("PatchCore", ma.patchcore?.assessment || "NOT_VERIFIED", ma.patchcore?.detail) +
        mCard("YOLO", ma.yolo?.assessment || "NOT_AVAILABLE", ma.yolo?.detail) +
        mCard("OpenCV & Shape", ma.opencv?.assessment || "OK", ma.opencv?.detail);
    }
    if (window._switchResView) {
      window._switchResView("annotated");
    }

    // Multi-angle strip
    const multiWrap = document.getElementById("res-multi-angles");
    if (rec.multi_angle_urls && rec.multi_angle_urls.length) {
      multiWrap.classList.remove("hidden");
      multiWrap.innerHTML = rec.multi_angle_urls
        .map(
          (u) => `<div class="thumb-item"><img src="${QCApp.escapeHtml(QCApp.mediaUrl(u))}" alt="Angle" /></div>`
        )
        .join("");
    }

    // Metadata
    document.getElementById("meta-product-id").textContent = rec.product_id || "-";
    document.getElementById("meta-part-number").textContent = rec.part_number || "-";
    document.getElementById("meta-product-name").textContent = rec.product_name || "-";
    document.getElementById("meta-mat-wo").textContent = `${rec.material || "-"} / ${rec.work_order || "-"}`;
    const scoreVal = rec.score ?? (rec.opencv_analysis && rec.opencv_analysis.contract_score);
    const threshVal = rec.threshold ?? (rec.opencv_analysis && rec.opencv_analysis.contract_threshold);
    const base = rec.baseline || (rec.opencv_analysis && rec.opencv_analysis.patchcore_baseline) || null;
    const comp = rec.shape_completeness || (rec.opencv_analysis && rec.opencv_analysis.shape_completeness) || null;
    document.getElementById("meta-conf").textContent =
      scoreVal != null && threshVal != null
        ? `Raw ${Number(scoreVal).toFixed(3)} / th ${Number(threshVal).toFixed(3)}${base && base.baseline_ratio != null ? ` (${base.baseline_ratio}× base)` : ""}`
        : rec.avg_confidence > 0
        ? `Raw ${Number(rec.avg_confidence).toFixed(3)}`
        : "N/A";
    document.getElementById("meta-counts").textContent = `NOK: ${rec.defect_count || 0} · OK: ${rec.ok_region_count || 0}`;

    // Detections list
    const detList = document.getElementById("res-detections-list");
    const dets = rec.detections || [];
    if (!dets.length) {
      detList.innerHTML = `<div class="form-hint">ไม่พบ Bounding Box ที่บันทึกไว้</div>`;
    } else {
      detList.innerHTML = dets
        .map((d) => {
          const isOk = d.status_tag === "OK";
          const bboxTxt = Array.isArray(d.bbox) ? d.bbox.map((v) => Math.round(v)).join(", ") : "-";
          const detailLine = d.detail_th ? `<div class="list-sub" style="color:var(--text-secondary);">${QCApp.escapeHtml(d.detail_th)}</div>` : "";
          return `
            <div class="list-row">
              <span class="badge ${isOk ? "badge-ok" : "badge-ng"}">${isOk ? "OK" : "NOK"}</span>
              <div class="list-meta">
                <div class="list-title">${QCApp.escapeHtml(d.class_name)}</div>
                ${detailLine}
                <div class="list-sub">Confidence ${(d.confidence * 100).toFixed(1)}% · Box [${bboxTxt}] · ${d.source || ""}</div>
              </div>
            </div>`;
        })
        .join("");
    }

    // OpenCV & PatchCore Raw Distance / Baseline Grid
    const cv = rec.opencv_analysis || {};
    const q = cv.quality || {};
    const ed = cv.edge_detection || {};
    const seg = cv.segmentation || {};
    const baseRows = base
      ? `
      <div class="kv-item"><div class="kv-k">OK Baseline (Mean / Max)</div><div class="kv-v tabular">${Number(base.ok_baseline_mean || 0).toFixed(3)} / ${Number(base.ok_baseline_max || 0).toFixed(3)}</div></div>
      <div class="kv-item"><div class="kv-k">Global / Peak Tile Dist</div><div class="kv-v tabular">${Number(base.global_distance ?? scoreVal ?? 0).toFixed(3)} / ${Number(base.max_tile_distance ?? scoreVal ?? 0).toFixed(3)}</div></div>`
      : "";
    const compRow = comp
      ? `<div class="kv-item"><div class="kv-k">Shape Completeness (AR)</div><div class="kv-v tabular">${QCApp.escapeHtml(comp.status || "-")} · AR ${comp.test_ar != null ? Number(comp.test_ar).toFixed(2) : "-"}${comp.ok_ar_mean != null ? ` vs OK ${Number(comp.ok_ar_mean).toFixed(2)} (${comp.ar_dev_pct > 0 ? "+" : ""}${comp.ar_dev_pct}%)` : ""}</div></div>`
      : "";
    document.getElementById("res-opencv-grid").innerHTML = `
      ${baseRows}
      ${compRow}
      <div class="kv-item"><div class="kv-k">Resolution</div><div class="kv-v tabular">${cv.image_width || 0} × ${cv.image_height || 0} px</div></div>
      <div class="kv-item"><div class="kv-k">Sharpness (Laplacian)</div><div class="kv-v tabular">${q.sharpness_score ?? "-"} ${q.is_blurry ? "(Blurry)" : "(Clear)"}</div></div>
      <div class="kv-item"><div class="kv-k">Brightness / Contrast</div><div class="kv-v tabular">${q.brightness_mean ?? "-"} / ${q.contrast_std ?? "-"}</div></div>
      <div class="kv-item"><div class="kv-k">Edge Density (Canny)</div><div class="kv-v tabular">${ed.edge_density !== undefined ? (ed.edge_density * 100).toFixed(2) + "%" : "-"}</div></div>
      <div class="kv-item"><div class="kv-k">Valid Contours</div><div class="kv-v tabular">${seg.valid_contours ?? "-"} / ${seg.total_contours ?? "-"}</div></div>
    `;

    // Metrology Grid
    const m = rec.measurement || {};
    const mBadge = document.getElementById("res-metrology-badge");
    if (m.defect_only_mode) {
      mBadge.textContent = "Defect-Only Mode";
      mBadge.className = "badge badge-blue";
    } else if (!m.calibrated) {
      mBadge.textContent = "Uncalibrated";
      mBadge.className = "badge badge-neutral";
    } else if (m.within_tolerance === true) {
      mBadge.textContent = "Within Tolerance";
      mBadge.className = "badge badge-ok";
    } else if (m.within_tolerance === false) {
      mBadge.textContent = "Out of Tolerance";
      mBadge.className = "badge badge-ng";
    } else {
      mBadge.textContent = "Measured";
      mBadge.className = "badge badge-blue";
    }
    document.getElementById("res-metrology-summary").textContent = m.summary || "-";
    document.getElementById("res-metrology-grid").innerHTML = `
      <div class="kv-item"><div class="kv-k">Width × Height (px)</div><div class="kv-v tabular">${m.width_px || 0} × ${m.height_px || 0} px</div></div>
      <div class="kv-item"><div class="kv-k">Width × Height (mm)</div><div class="kv-v tabular">${m.width_mm != null ? `${m.width_mm} × ${m.height_mm} mm` : "N/A"}</div></div>
      <div class="kv-item"><div class="kv-k">Standard / Tolerance</div><div class="kv-v tabular">${m.standard_width_mm != null ? `${m.standard_width_mm} mm (±${m.tolerance_mm} mm)` : "-"}</div></div>
      <div class="kv-item"><div class="kv-k">Shape / Circularity</div><div class="kv-v">${QCApp.escapeHtml(m.shape_type || "-")} (${m.circularity || 0})</div></div>
    `;

    // 10-Point Verifications
    const vers = rec.verifications || [];
    const passCount = vers.filter((v) => v.status === "PASS").length;
    document.getElementById("res-verify-summary").textContent = `PASS ${passCount} / ${vers.length}`;
    document.getElementById("res-verifications-list").innerHTML = vers
      .map(
        (v) => `
        <div class="verify-item">
          <div style="display:flex;gap:10px;align-items:flex-start;flex:1;">
            <span class="verify-num">${v.step_number}</span>
            <div>
              <div style="font-size:14px;font-weight:600;color:var(--text-primary);">
                ${QCApp.escapeHtml(v.rule_name)}
                <span style="font-weight:400;color:var(--text-muted);font-size:12px;"> · ${QCApp.escapeHtml(v.rule_name_th || "")}</span>
              </div>
              <div style="font-size:12.5px;color:var(--text-secondary);margin-top:2px;">${QCApp.escapeHtml(v.detail || "")}</div>
            </div>
          </div>
          <span class="badge ${QCApp.badgeClass(v.status)}">${QCApp.escapeHtml(v.status)}</span>
        </div>`
      )
      .join("");

    if (window.lucide) window.lucide.createIcons();
  }

  async function syncToSupabase() {
    if (!currentRecord) return;
    try {
      const saved = await QCApp.cloudSaveInspection({
        ...currentRecord,
        original_image_url: QCApp.mediaUrl(currentRecord.original_image_url || ""),
        annotated_image_url: QCApp.mediaUrl(currentRecord.annotated_image_url || ""),
      });
      if (saved.synced_supabase) {
        currentRecord = saved;
        QCApp.showToast("บันทึกข้อมูลไปยัง Supabase Cloud สำเร็จ", "success");
      } else {
        QCApp.showToast(`Sync Supabase ไม่สำเร็จ: ${saved.sync_error || "Unknown error"}`, "warning", 5000);
      }
    } catch (err) {
      QCApp.showToast(`Sync Supabase ไม่สำเร็จ: ${err.message}`, "warning", 5000);
    }
  }
})();
