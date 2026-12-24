/**
 * Inspection Page Controller (inspection.html)
 * - Real Web MediaDevices API with rear camera (facingMode: environment)
 * - Works seamlessly in BOTH:
 *     1) Python FastAPI YOLO + OpenCV mode (when Backend URL / local server is active)
 *     2) Standalone Vercel + Supabase Cloud Mode (runs Scale-Invariant Mobile Vision right on the phone!)
 */

(() => {
  let mediaStream = null;
  let capturedFile = null;
  let extraFiles = [];
  let savedProducts = [];
  let usePythonBackend = false;
  let lastResult = null;

  document.addEventListener("DOMContentLoaded", async () => {
    QCLayout.mount("inspect");
    bindEvents();
    await loadInitialState();
  });

  async function loadInitialState() {
    if (QCApp.hasPythonBackend()) {
      try {
        const [status, prodRes] = await Promise.all([
          QCApp.apiFetch("/api/system/status"),
          QCApp.apiFetch("/api/products"),
        ]);
        usePythonBackend = true;
        const warnEl = document.getElementById("inspect-model-warning");
        if (!status.model_ready && warnEl) {
          warnEl.classList.remove("hidden");
        }
        savedProducts = prodRes.items || [];
        populateProducts(savedProducts);
        return;
      } catch {
        usePythonBackend = false;
      }
    }

    // Standalone Supabase Cloud Mode (Free MobileNet v2 PatchCore)
    usePythonBackend = false;
    const [model, prods] = await Promise.all([
      QCApp.cloudGetBrowserModel(),
      QCApp.cloudListProducts(),
    ]);
    const ready = Boolean(model && (model.version === "patchcore-v4" || model.version === "patchcore-v3") && model.ok_tile_banks?.length);
    const warnEl = document.getElementById("inspect-model-warning");
    if (!ready && warnEl) {
      warnEl.classList.remove("hidden");
    } else if (ready && window.QCBrowserVision && window.QCBrowserVision.ensureMobileNet) {
      QCBrowserVision.ensureMobileNet();
    }
    savedProducts = prods || [];
    populateProducts(savedProducts);
  }

  function populateProducts(items) {
    const sel = document.getElementById("product-select");
    sel.innerHTML = `<option value="">-- กรอกข้อมูลเอง / ชิ้นงานทั่วไป --</option>`;
    for (const p of items) {
      const opt = document.createElement("option");
      opt.value = p.product_id;
      opt.textContent = `${p.product_id} — ${p.product_name}${p.part_number ? ` (${p.part_number})` : ""}`;
      sel.appendChild(opt);
    }
  }

  function bindEvents() {
    document.getElementById("btn-open-camera").addEventListener("click", openRearCamera);
    document.getElementById("btn-capture").addEventListener("click", captureFromVideo);
    document.getElementById("btn-retake").addEventListener("click", resetCapture);

    document.getElementById("gallery-input").addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) setSelectedImage(e.target.files[0]);
    });

    document.getElementById("native-camera-input").addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) setSelectedImage(e.target.files[0]);
    });

    document.getElementById("multi-angle-input").addEventListener("change", (e) => {
      const files = Array.from(e.target.files || []);
      if (files.length) {
        extraFiles.push(...files);
        renderExtraThumbs();
      }
      e.target.value = "";
    });

    document.getElementById("product-select").addEventListener("change", (e) => {
      const pid = e.target.value;
      const found = savedProducts.find((p) => p.product_id === pid);
      if (found) {
        document.getElementById("input-product-id").value = found.product_id || "";
        document.getElementById("input-part-number").value = found.part_number || "";
        document.getElementById("input-product-name").value = found.product_name || "";
        document.getElementById("input-material").value = found.material || "";
        document.getElementById("input-work-order").value = found.work_order || "";
        document.getElementById("toggle-defect-only").checked = Boolean(found.defect_only_mode ?? true);
      }
    });

    document.getElementById("btn-run-inspection").addEventListener("click", runInspection);
    document.getElementById("btn-confirm-ok")?.addEventListener("click", () => applyOperatorDecision("OK"));
    document.getElementById("btn-confirm-ng")?.addEventListener("click", () => applyOperatorDecision("NG"));
    document.getElementById("btn-send-to-training")?.addEventListener("click", sendCurrentToTraining);

    const setResultView = (mode) => {
      document.getElementById("tab-show-annotated").classList.toggle("active", mode === "annotated");
      document.getElementById("tab-show-heatmap")?.classList.toggle("active", mode === "heatmap");
      document.getElementById("tab-show-fgdebug")?.classList.toggle("active", mode === "fgdebug");
      document.getElementById("tab-show-reference")?.classList.toggle("active", mode === "reference");
      document.getElementById("tab-show-original").classList.toggle("active", mode === "original");
      document.getElementById("result-annotated-img").classList.toggle("hidden", mode !== "annotated");
      document.getElementById("inspect-bbox-overlay")?.classList.toggle("hidden", mode !== "annotated");
      document.getElementById("result-heatmap-img")?.classList.toggle("hidden", mode !== "heatmap");
      document.getElementById("result-fgdebug-img")?.classList.toggle("hidden", mode !== "fgdebug");
      document.getElementById("result-reference-pane")?.classList.toggle("hidden", mode !== "reference");
      document.getElementById("result-original-img").classList.toggle("hidden", mode !== "original");
    };
    window._setInspectResultView = setResultView;
    document.getElementById("tab-show-annotated").addEventListener("click", () => setResultView("annotated"));
    document.getElementById("tab-show-heatmap")?.addEventListener("click", () => setResultView("heatmap"));
    document.getElementById("tab-show-fgdebug")?.addEventListener("click", () => setResultView("fgdebug"));
    document.getElementById("tab-show-reference")?.addEventListener("click", () => setResultView("reference"));
    document.getElementById("tab-show-original").addEventListener("click", () => setResultView("original"));
  }

  function showCameraError(message) {
    const box = document.getElementById("camera-error-box");
    const txt = document.getElementById("camera-error-text");
    txt.textContent = message;
    box.classList.remove("hidden");
  }

  function hideCameraError() {
    document.getElementById("camera-error-box").classList.add("hidden");
  }

  async function openRearCamera() {
    hideCameraError();
    stopCameraStream();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showCameraError(
        window.isSecureContext
          ? "เบราว์เซอร์นี้ไม่รองรับ Web Camera API — กรุณากดปุ่ม 'กล้องมือถือ (Native)' หรือ 'เลือกจาก Gallery' แทน"
          : "เบราว์เซอร์มือถือต้องใช้ HTTPS สำหรับเปิดกล้องสด — กรุณาเปิดผ่าน Vercel (HTTPS) หรือกด 'กล้องมือถือ (Native)' แทน"
      );
      return;
    }

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280 },
          height: { ideal: 960 },
        },
        audio: false,
      });
      const video = document.getElementById("camera-video");
      video.srcObject = mediaStream;
      await video.play();

      video.classList.remove("hidden");
      document.getElementById("camera-guide").classList.remove("hidden");
      document.getElementById("camera-placeholder").classList.add("hidden");
      document.getElementById("preview-image").classList.add("hidden");
      document.getElementById("btn-open-camera").classList.add("hidden");
      document.getElementById("btn-capture").classList.remove("hidden");
      document.getElementById("btn-retake").classList.add("hidden");

      const badge = document.getElementById("camera-state-badge");
      badge.textContent = "Live Rear Camera";
      badge.className = "badge badge-ok";
    } catch (err) {
      let reason = "ไม่สามารถเปิดกล้องได้";
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        reason = "ไม่ได้รับอนุญาตให้เข้าถึงกล้อง กรุณาอนุญาตสิทธิ์กล้องในเบราว์เซอร์ หรือใช้ปุ่ม 'เลือกจาก Gallery' แทน";
      } else if (err.name === "NotFoundError") {
        reason = "ไม่พบกล้องในอุปกรณ์นี้ กรุณาใช้ปุ่ม 'เลือกจาก Gallery' แทน";
      } else {
        reason = `เปิดกล้องไม่สำเร็จ (${err.message || err.name}) — กรุณาใช้ปุ่ม 'กล้องมือถือ (Native)' หรือ 'เลือกจาก Gallery' แทน`;
      }
      showCameraError(reason);
    }
  }

  function captureFromVideo() {
    const video = document.getElementById("camera-video");
    if (!video.videoWidth || !video.videoHeight) {
      QCApp.showToast("กล้องยังไม่พร้อม กรุณารอสักครู่", "warning");
      return;
    }

    const canvas = document.getElementById("capture-canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        const file = new File([blob], `capture_${Date.now()}.jpg`, { type: "image/jpeg" });
        stopCameraStream();
        setSelectedImage(file);
      },
      "image/jpeg",
      0.92
    );
  }

  function setSelectedImage(file) {
    stopCameraStream();
    hideCameraError();
    capturedFile = file;

    const preview = document.getElementById("preview-image");
    const reader = new FileReader();
    reader.onload = () => {
      preview.src = reader.result;
      preview.classList.remove("hidden");
    };
    reader.readAsDataURL(file);

    document.getElementById("camera-video").classList.add("hidden");
    document.getElementById("camera-guide").classList.add("hidden");
    document.getElementById("camera-placeholder").classList.add("hidden");
    document.getElementById("btn-capture").classList.add("hidden");
    document.getElementById("btn-open-camera").classList.remove("hidden");
    document.getElementById("btn-retake").classList.remove("hidden");

    const badge = document.getElementById("camera-state-badge");
    badge.textContent = "Image Ready";
    badge.className = "badge badge-blue";
  }

  function resetCapture() {
    stopCameraStream();
    capturedFile = null;
    document.getElementById("preview-image").classList.add("hidden");
    document.getElementById("camera-placeholder").classList.remove("hidden");
    document.getElementById("btn-retake").classList.add("hidden");
    document.getElementById("btn-capture").classList.add("hidden");
    document.getElementById("btn-open-camera").classList.remove("hidden");
    const badge = document.getElementById("camera-state-badge");
    badge.textContent = "Standby";
    badge.className = "badge badge-neutral";
  }

  function stopCameraStream() {
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
  }

  function renderExtraThumbs() {
    const strip = document.getElementById("multi-angle-strip");
    if (!extraFiles.length) {
      strip.classList.add("hidden");
      strip.innerHTML = "";
      return;
    }
    strip.classList.remove("hidden");
    strip.innerHTML = "";
    extraFiles.forEach((f, idx) => {
      const wrap = document.createElement("div");
      wrap.className = "thumb-item";
      const img = document.createElement("img");
      img.src = URL.createObjectURL(f);
      const rm = document.createElement("button");
      rm.type = "button";
      rm.className = "thumb-remove";
      rm.textContent = "×";
      rm.onclick = () => {
        extraFiles.splice(idx, 1);
        renderExtraThumbs();
      };
      wrap.appendChild(img);
      wrap.appendChild(rm);
      strip.appendChild(wrap);
    });
  }

  async function runInspection() {
    if (!capturedFile) {
      QCApp.showToast("กรุณาถ่ายภาพชิ้นงานหรือเลือกภาพจาก Gallery ก่อน", "warning");
      return;
    }

    const btn = document.getElementById("btn-run-inspection");
    const origHtml = btn.innerHTML;
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner"></span><span>กำลังตรวจสอบและวิเคราะห์ภาพ...</span>`;

    const productInfo = {
      product_id: document.getElementById("input-product-id").value.trim(),
      part_number: document.getElementById("input-part-number").value.trim(),
      product_name: document.getElementById("input-product-name").value.trim(),
      material: document.getElementById("input-material").value.trim(),
      work_order: document.getElementById("input-work-order").value.trim(),
    };
    const defectOnly = document.getElementById("toggle-defect-only")?.checked ?? true;
    const useFgIsolation = document.getElementById("toggle-fg-isolation")?.checked ?? true;
    const cameraAngle = document.getElementById("input-camera-angle")?.value || "Front";

    try {
      let result = null;
      if (usePythonBackend) {
        const fd = new FormData();
        fd.append("file", capturedFile);
        for (const ef of extraFiles) fd.append("extra_files", ef);
        fd.append("product_id", productInfo.product_id);
        fd.append("part_number", productInfo.part_number);
        fd.append("product_name", productInfo.product_name);
        fd.append("material", productInfo.material);
        fd.append("work_order", productInfo.work_order);
        fd.append("camera_angle", cameraAngle);
        fd.append("defect_only_mode", defectOnly ? "true" : "false");
        fd.append("use_foreground_isolation", useFgIsolation ? "true" : "false");

        result = await QCApp.apiFetch("/api/inspection/run", {
          method: "POST",
          body: fd,
        });
      } else {
        const [model, settingsBundle, trainingSamples] = await Promise.all([
          QCApp.cloudGetBrowserModel(),
          QCApp.cloudGetSettings(),
          QCApp.cloudListTrainingSamples(),
        ]);
        const prodStd = savedProducts.find((p) => p.product_id === productInfo.product_id) || null;
        const computed = await QCBrowserVision.inspectImage(
          capturedFile,
          productInfo,
          prodStd,
          model,
          settingsBundle,
          defectOnly,
          trainingSamples,
          useFgIsolation,
          (stepNum, stepText) => {
            btn.innerHTML = `<span class="spinner"></span><span>ขั้นที่ ${stepNum}/11: ${QCApp.escapeHtml(stepText)}</span>`;
          },
          cameraAngle
        );
        result = await QCApp.cloudSaveInspection(computed);
      }

      renderInlineResult(result);
      QCApp.showToast(
        `ตรวจสอบเสร็จสิ้น: ${result.decision}${result.synced_supabase ? " (บันทึก Supabase แล้ว)" : ""}`,
        result.decision === "OK" ? "success" : result.decision === "NG" ? "error" : "warning"
      );
    } catch (err) {
      QCApp.showToast(err.message || "เกิดข้อผิดพลาดในการตรวจสอบ", "error", 5000);
    } finally {
      btn.disabled = false;
      btn.innerHTML = origHtml;
      if (window.lucide) window.lucide.createIcons();
    }
  }

  async function sendCurrentToTraining() {
    if (!lastResult) return;
    const btn = document.getElementById("btn-send-to-training");
    if (btn) btn.disabled = true;
    try {
      if (usePythonBackend && lastResult.id) {
        const r = await QCApp.apiFetch(`/api/inspection/result/${encodeURIComponent(lastResult.id)}/send-to-training`, { method: "POST" });
        QCApp.showToast(`ส่งเข้า Training Center แล้ว (PENDING_REVIEW · AI Pre-Annotations: ${r.ai_pre_annotations_count})`, "success", 4500);
      } else {
        await QCApp.cloudSubmitFeedbackSample(lastResult);
        QCApp.showToast("ส่งเข้า Training Center แล้ว (สถานะ PENDING_REVIEW — ยืนยัน Dataset ได้ในหน้า Settings)", "success", 4500);
      }
    } catch (err) {
      QCApp.showToast(`ส่งเข้า Training Center ไม่สำเร็จ: ${err.message}`, "error", 4500);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function renderClickableOverlays(res, overlayId, detailId, imgId) {
    const overlay = document.getElementById(overlayId);
    const detail = document.getElementById(detailId);
    const imgEl = document.getElementById(imgId);
    if (!overlay || !detail || !imgEl) return;
    overlay.innerHTML = "";
    detail.classList.add("hidden");

    const imgW = Number(res.opencv_analysis?.image_width || imgEl.naturalWidth || 1);
    const imgH = Number(res.opencv_analysis?.image_height || imgEl.naturalHeight || 1);
    const items = [];

    // 1) Real YOLO Detections (strictly source = yolo_detection)
    for (const d of res.boxes || res.detections || []) {
      const coords = d.xyxy || d.bbox;
      if (!Array.isArray(coords) || coords.length !== 4) continue;
      const isNorm = Math.max(...coords) <= 1.05;
      const nx1 = isNorm ? coords[0] : coords[0] / imgW;
      const ny1 = isNorm ? coords[1] : coords[1] / imgH;
      const nx2 = isNorm ? coords[2] : coords[2] / imgW;
      const ny2 = isNorm ? coords[3] : coords[3] / imgH;
      items.push({
        source: "yolo_detection",
        sourceLabel: "YOLO Detection",
        className: d.label || d.class_name || "OTHER_DEFECT",
        statusTag: d.status_tag || "NOK",
        confidence: d.confidence,
        severity: d.status_tag === "OK" ? "NONE" : "HIGH",
        description: `YOLO real bounding box (confidence ${Math.round((d.confidence || 0) * 100)}%)`,
        location: `px [${coords.map((v) => Math.round(v)).join(", ")}]`,
        normBox: [nx1, ny1, nx2, ny2],
      });
    }

    // 2) AI Vision Proposals (strictly source = ai_vision_proposal — NEVER mixed with YOLO!)
    const proposals = res.ai_vision_proposals || res.ai_vision_judge?.defects || res.opencv_analysis?.ai_vision_judge?.defects || [];
    for (const p of proposals) {
      const pb = p.proposed_bbox;
      if (!Array.isArray(pb) || pb.length !== 4) continue;
      items.push({
        source: "ai_vision_proposal",
        sourceLabel: "AI Vision Proposal",
        className: p.type || "OTHER_DEFECT",
        statusTag: "NOK",
        confidence: res.ai_vision_judge?.confidence ?? null,
        severity: p.severity || "MEDIUM",
        description: p.description || "AI Vision Proposed Defect Region",
        location: p.location_description || "บนตัวชิ้นงาน",
        normBox: pb,
      });
    }

    if (!items.length) return;
    items.forEach((it, idx) => {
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
          <div class="form-hint" style="margin-top:4px;">Severity: ${QCApp.escapeHtml(it.severity)} · Position: ${QCApp.escapeHtml(it.location)} · Box: [${it.normBox.map((v) => Number(v).toFixed(2)).join(", ")}]</div>
        `;
      });
      overlay.appendChild(div);
    });
  }

  function updateOverrideButtons(decision) {
    const okBtn = document.getElementById("btn-confirm-ok");
    const ngBtn = document.getElementById("btn-confirm-ng");
    if (!okBtn || !ngBtn) return;
    const d = String(decision || "").toUpperCase();
    okBtn.className = `btn btn-sm ${d === "OK" ? "btn-ok" : "btn-ok-outline"}`;
    ngBtn.className = `btn btn-sm ${d === "NG" ? "btn-ng" : "btn-ng-outline"}`;
  }

  async function applyOperatorDecision(newDecision) {
    if (!lastResult) return;
    const okBtn = document.getElementById("btn-confirm-ok");
    const ngBtn = document.getElementById("btn-confirm-ng");
    if (okBtn) okBtn.disabled = true;
    if (ngBtn) ngBtn.disabled = true;

    try {
      let updated = null;
      if (usePythonBackend && lastResult.id) {
        updated = await QCApp.apiFetch(`/api/inspection/result/${encodeURIComponent(lastResult.id)}/decision`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ decision: newDecision }),
        });
      } else {
        let newAnnotatedUrl = lastResult.annotated_image_url;
        if (window.QCBrowserVision && QCBrowserVision.renderManualVerdictImage && lastResult.original_image_url) {
          const fgBbox =
            (lastResult.opencv_analysis && lastResult.opencv_analysis.fg_bbox) ||
            lastResult.fg_bbox ||
            null;
          try {
            newAnnotatedUrl = await QCBrowserVision.renderManualVerdictImage(
              lastResult.original_image_url,
              fgBbox,
              newDecision,
              lastResult.score,
              lastResult.threshold
            );
          } catch {
            // keep existing annotated image if canvas redraw fails
          }
        }
        updated = await QCApp.cloudUpdateInspectionDecision(lastResult, newDecision, {
          annotated_image_url: newAnnotatedUrl,
        });
      }

      if (updated) {
        renderInlineResult(updated, { scroll: false });
        QCApp.showToast(
          `ยืนยันผล ${updated.decision} แล้ว${updated.synced_supabase !== false ? " (บันทึก Supabase แล้ว — หน้า Home อัปเดตทันที)" : ""}`,
          updated.decision === "OK" ? "success" : "error"
        );
      }
    } catch (err) {
      QCApp.showToast(`บันทึกสถานะไม่สำเร็จ: ${err.message}`, "error", 4500);
    } finally {
      if (okBtn) okBtn.disabled = false;
      if (ngBtn) ngBtn.disabled = false;
    }
  }

  function renderInlineResult(res, opts = {}) {
    lastResult = res;
    const sec = document.getElementById("inline-result-section");
    sec.classList.remove("hidden");

    const banner = document.getElementById("inline-verdict-banner");
    banner.className = `verdict-banner ${res.decision}`;
    document.getElementById("inline-decision").textContent = res.decision;
    document.getElementById("inline-reason").textContent = res.decision_reason || "";
    document.getElementById("inline-defect-count").textContent = res.defect_count ?? 0;
    updateOverrideButtons(res.decision);

    const targetId = res.id || res.inspection_code;
    document.getElementById("btn-view-full-report").href = `result.html?id=${encodeURIComponent(targetId)}`;

    const annImg = document.getElementById("result-annotated-img");
    const heatImg = document.getElementById("result-heatmap-img");
    const heatTab = document.getElementById("tab-show-heatmap");
    const fgImg = document.getElementById("result-fgdebug-img");
    const fgTab = document.getElementById("tab-show-fgdebug");
    const origImg = document.getElementById("result-original-img");
    annImg.src = QCApp.mediaUrl(res.annotated_image_url);
    origImg.src = QCApp.mediaUrl(res.original_image_url);
    renderClickableOverlays(res, "inspect-bbox-overlay", "inspect-bbox-detail", "result-annotated-img");

    const heatUrl = res.heatmap_url || res.heatmap_image_url || (res.opencv_analysis && res.opencv_analysis.heatmap_image_url) || "";
    const fgDebugUrl = res.foreground_debug_url || (res.opencv_analysis && res.opencv_analysis.foreground_debug_url) || "";
    const boxes = res.boxes || res.detections || [];

    if (heatImg && heatTab) {
      if (heatUrl) {
        heatImg.src = QCApp.mediaUrl(heatUrl);
        heatTab.classList.remove("hidden");
      } else {
        heatTab.classList.add("hidden");
      }
    }
    if (fgImg && fgTab) {
      if (fgDebugUrl) {
        fgImg.src = QCApp.mediaUrl(fgDebugUrl);
        fgTab.classList.remove("hidden");
      } else {
        fgTab.classList.add("hidden");
      }
    }

    const refTab = document.getElementById("tab-show-reference");
    const refPane = document.getElementById("result-reference-pane");
    const refOkUrls = res.reference_ok_urls || (res.opencv_analysis && res.opencv_analysis.reference_ok_urls) || [];
    const refNgUrls = res.reference_ng_urls || (res.opencv_analysis && res.opencv_analysis.reference_ng_urls) || [];
    if (refTab && refPane) {
      if (refOkUrls.length || refNgUrls.length) {
        refTab.classList.remove("hidden");
        refPane.innerHTML = `
          <div style="font-size:12px;font-weight:700;margin-bottom:8px;">Reference Images สำหรับเปรียบเทียบ (${QCApp.escapeHtml(res.product_id || "GENERAL")})</div>
          <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:8px;">
            ${refOkUrls.map((u, idx) => `<div style="text-align:center;"><img src="${QCApp.escapeHtml(QCApp.mediaUrl(u))}" style="width:100%;height:120px;object-fit:contain;background:#1e293b;border-radius:8px;border:2px solid #16a34a;" /><div style="font-size:11px;margin-top:3px;color:#86efac;">Reference OK #${idx + 1}</div></div>`).join("")}
            ${refNgUrls.map((u, idx) => `<div style="text-align:center;"><img src="${QCApp.escapeHtml(QCApp.mediaUrl(u))}" style="width:100%;height:120px;object-fit:contain;background:#1e293b;border-radius:8px;border:2px solid #dc2626;" /><div style="font-size:11px;margin-top:3px;color:#fca5a5;">Reference NG #${idx + 1}</div></div>`).join("")}
          </div>`;
      } else {
        refTab.classList.add("hidden");
      }
    }

    // Recommendations Box
    const recBox = document.getElementById("inline-recommendations-box");
    const recs = res.recommendations || (res.opencv_analysis && res.opencv_analysis.recommendations) || [];
    if (recBox) {
      if (recs.length) {
        recBox.classList.remove("hidden");
        recBox.innerHTML = `<i data-lucide="lightbulb"></i><div><strong>คำแนะนำ:</strong> ${recs.map((x) => QCApp.escapeHtml(x)).join(" · ")}</div>`;
      } else {
        recBox.classList.add("hidden");
      }
    }

    // 4-Model Assessment Breakdown Cards
    const modelsGrid = document.getElementById("inline-models-grid");
    const ma = res.model_assessments || (res.opencv_analysis && res.opencv_analysis.model_assessments) || null;
    if (modelsGrid && ma) {
      const card = (title, badgeTxt, subHtml) => `
        <div class="kv-item" style="display:flex;flex-direction:column;gap:4px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
            <span class="kv-k" style="margin:0;">${title}</span>
            <span class="badge ${QCApp.badgeClass(badgeTxt)}">${QCApp.escapeHtml(badgeTxt)}</span>
          </div>
          <div style="font-size:12px;color:var(--text-secondary);line-height:1.4;">${subHtml}</div>
        </div>`;
      const aiV = ma.ai_vision || {};
      const aiDefectsTxt = (aiV.defects || []).length
        ? `<br/><span style="color:var(--ng-text);">ตำหนิ: ${aiV.defects.map((d) => `${QCApp.escapeHtml(d.type)} (${QCApp.escapeHtml(d.location_description || "")})`).join(", ")}</span>`
        : "";
      modelsGrid.innerHTML =
        card("AI Vision Judge", aiV.assessment || "NOT_AVAILABLE", `${QCApp.escapeHtml(aiV.reasoning_summary || "-")}${aiV.confidence ? ` (${Math.round(aiV.confidence * 100)}%)` : ""}${aiDefectsTxt}`) +
        card("PatchCore", ma.patchcore?.assessment || "NOT_VERIFIED", QCApp.escapeHtml(ma.patchcore?.detail || "-")) +
        card("YOLO", ma.yolo?.assessment || "NOT_AVAILABLE", QCApp.escapeHtml(ma.yolo?.detail || "NOT_AVAILABLE")) +
        card("OpenCV & Shape", ma.opencv?.assessment || "OK", QCApp.escapeHtml(ma.opencv?.detail || "-"));
    }

    // Default to clean OK/NOK bounding box frame (never opaque heatmap unless clicked)
    const debugOn = document.getElementById("toggle-fg-debug")?.checked;
    if (debugOn && fgDebugUrl) {
      window._setInspectResultView("fgdebug");
    } else {
      window._setInspectResultView("annotated");
    }

    document.getElementById("inline-model-used").textContent = `${res.runtime_mode || (usePythonBackend ? "Full Python Backend" : "Standalone Cloud")} · ${res.model_used || "Not Ready"}`;
    const base = res.baseline || (res.opencv_analysis && res.opencv_analysis.patchcore_baseline) || null;
    const comp = res.shape_completeness || (res.opencv_analysis && res.opencv_analysis.shape_completeness) || null;

    document.getElementById("inline-score-threshold").textContent =
      res.score != null && res.threshold != null
        ? `${Number(res.score).toFixed(3)} / ${Number(res.threshold).toFixed(3)}${base && base.baseline_ratio != null ? ` (${base.baseline_ratio}× base)` : ""}`
        : "N/A";
    const baseEl = document.getElementById("inline-baseline");
    if (baseEl) {
      baseEl.textContent = base
        ? `Mean ${Number(base.ok_baseline_mean || 0).toFixed(3)} · Max ${Number(base.ok_baseline_max || 0).toFixed(3)} · Std ${Number(base.ok_baseline_std || 0).toFixed(3)}`
        : "N/A";
    }
    const compEl = document.getElementById("inline-completeness");
    if (compEl) {
      if (comp && comp.checked) {
        compEl.textContent = `${comp.status} · AR ${Number(comp.test_ar).toFixed(2)} vs ${Number(comp.ok_ar_mean).toFixed(2)} (${comp.ar_dev_pct > 0 ? "+" : ""}${comp.ar_dev_pct}%)`;
      } else if (comp && comp.test_ar != null) {
        compEl.textContent = `AR ${Number(comp.test_ar).toFixed(2)} (${comp.status || "Info"})`;
      } else {
        compEl.textContent = "-";
      }
    }
    document.getElementById("inline-ok-nok").textContent = `NOK: ${res.defect_count || 0} · OK: ${res.ok_region_count || 0}`;
    document.getElementById("inline-time").textContent = `${res.processing_time_ms || 0} ms`;

    // Optional Advisory Assistant Note (strictly supplementary, NOT decision maker)
    const advBox = document.getElementById("inline-advisory-box");
    const advisory = res.advisory || (res.opencv_analysis && res.opencv_analysis.advisory);
    if (advBox) {
      if (advisory && advisory.advisory_summary_th) {
        advBox.classList.remove("hidden");
        advBox.innerHTML = `<i data-lucide="info"></i><div><strong>AI Advisory (คำอธิบายเสริม — ไม่ใช่ตัวตัดสินหลัก):</strong> ${QCApp.escapeHtml(advisory.advisory_summary_th)}</div>`;
      } else {
        advBox.classList.add("hidden");
      }
    }

    const list = document.getElementById("inline-defects-list");
    if (!boxes.length) {
      list.innerHTML = `
        <div class="alert alert-info">
          <i data-lucide="info"></i>
          <div>${
            !res.model_ready
              ? "โมเดลยังไม่พร้อมหรือเกิดข้อผิดพลาด (NOT_VERIFIED) — ไม่สร้างกรอบจำลอง"
              : heatUrl
              ? "โหมด PatchCore Anomaly Screening: แสดงกรอบ OK / NOK บนภาพหลัก และสามารถกดแท็บ Heatmap เพื่อดูความเข้มของจุดผิดปกติได้"
              : "ไม่พบกรอบตำหนิในภาพนี้"
          }</div>
        </div>`;
    } else {
      list.innerHTML = boxes
        .map((d) => {
          const isOk = d.status_tag === "OK";
          const label = d.label || d.class_name || "Defect";
          const coords = (d.xyxy || d.bbox || []).map((v) => Math.round(v)).join(", ");
          return `
            <div class="list-row">
              <span class="badge ${isOk ? "badge-ok" : "badge-ng"}">${isOk ? "OK" : "NOK"}</span>
              <div class="list-meta">
                <div class="list-title">${QCApp.escapeHtml(label)}</div>
                <div class="list-sub">Confidence: ${(d.confidence * 100).toFixed(1)}% · xyxy: [${coords}] · ${QCApp.escapeHtml(d.source || "yolo")}</div>
              </div>
            </div>`;
        })
        .join("");
    }

    if (window.lucide) window.lucide.createIcons();
    if (opts.scroll !== false) {
      sec.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  window.addEventListener("beforeunload", stopCameraStream);
})();
