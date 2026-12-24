/**
 * Settings & 10-Image Model Trainer Controller (settings.html)
 * Dual-Mode:
 *  - Python FastAPI Mode: Trains Ultralytics YOLO (best.pt) + OpenCV Reference Profile & syncs Supabase
 *  - Standalone Vercel + Supabase Cloud Mode: Saves 10+ annotated photos to Supabase & trains
 *    Scale-Invariant Mobile Vision Model directly on the phone, storing the model in Supabase!
 */

(() => {
  let usePythonBackend = false;

  // Annotator State
  let currentFile = null;
  let editingPendingSampleId = null;
  let loadedImg = null;
  let boxes = [];
  let drawTag = "NOK";
  let isDrawing = false;
  let startPt = null;
  let previewRect = null;
  let trainPollTimer = null;

  document.addEventListener("DOMContentLoaded", async () => {
    QCLayout.mount("settings");
    bindTabs();
    bindAnnotator();
    bindValidationTab();
    bindProductsForm();
    bindSettingsForm();
    bindConnectionForm();

    if (QCApp.hasPythonBackend()) {
      try {
        await QCApp.apiFetch("/api/system/status");
        usePythonBackend = true;
      } catch {
        usePythonBackend = false;
      }
    }

    if (window.location.hash === "#train") activateTab("train");
    if (window.location.hash === "#ai") activateTab("connection");
    await Promise.all([loadTrainingSamples(), loadTrainingStatus(), loadModelVersions(), loadProducts(), loadSettings(), refreshAIVisionBadge()]);
  });

  function bindTabs() {
    document.querySelectorAll("#settings-tabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    });
  }

  function activateTab(tabName) {
    document.querySelectorAll("#settings-tabs .tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabName);
    });
    ["train", "validation", "products", "vision", "connection"].forEach((t) => {
      const panel = document.getElementById(`panel-${t}`);
      if (panel) panel.classList.toggle("hidden", t !== tabName);
    });
  }

  // ------------------------------------------------------------------
  // 10-IMAGE ANNOTATOR CANVAS (Touch & Mouse)
  // ------------------------------------------------------------------
  function bindAnnotator() {
    const canvas = document.getElementById("annotator-canvas");

    const loadSelectedFile = (file) => {
      if (!file) return;
      currentFile = file;
      boxes = [];
      const img = new Image();
      img.onload = () => {
        loadedImg = img;
        const maxW = 900;
        const scale = img.width > maxW ? maxW / img.width : 1;
        canvas.width = Math.round(img.width * scale);
        canvas.height = Math.round(img.height * scale);
        redrawCanvas();
        renderBoxesList();
        document.getElementById("annotator-hint").textContent =
          "ลากนิ้วหรือเมาส์บนภาพเพื่อวาดกรอบสี่เหลี่ยมชี้จุดปกติ (OK) หรือจุดเสีย (NOK)";
      };
      img.src = URL.createObjectURL(file);
    };

    document.getElementById("train-file-input").addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) loadSelectedFile(e.target.files[0]);
      e.target.value = "";
    });
    document.getElementById("train-camera-input").addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) loadSelectedFile(e.target.files[0]);
      e.target.value = "";
    });

    const btnOk = document.getElementById("mode-box-ok");
    const btnNok = document.getElementById("mode-box-nok");
    btnOk.addEventListener("click", () => {
      drawTag = "OK";
      btnOk.className = "btn btn-ok btn-sm";
      btnOk.style.color = "#fff";
      btnNok.className = "btn btn-secondary btn-sm";
      btnNok.style.borderColor = "var(--ng)";
      btnNok.style.color = "var(--ng-text)";
    });
    btnNok.addEventListener("click", () => {
      drawTag = "NOK";
      btnNok.className = "btn btn-ng btn-sm";
      btnNok.style.color = "#fff";
      btnOk.className = "btn btn-secondary btn-sm";
      btnOk.style.borderColor = "var(--ok)";
      btnOk.style.color = "var(--ok-text)";
    });

    const getCanvasCoords = (evt) => {
      const rect = canvas.getBoundingClientRect();
      const clientX = evt.touches ? evt.touches[0].clientX : evt.clientX;
      const clientY = evt.touches ? evt.touches[0].clientY : evt.clientY;
      return {
        x: Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)),
        y: Math.max(0, Math.min(1, (clientY - rect.top) / rect.height)),
      };
    };

    const onStart = (e) => {
      if (!loadedImg) return;
      e.preventDefault();
      isDrawing = true;
      startPt = getCanvasCoords(e);
      previewRect = null;
    };

    const onMove = (e) => {
      if (!isDrawing || !loadedImg || !startPt) return;
      e.preventDefault();
      const pt = getCanvasCoords(e);
      previewRect = [
        Math.min(startPt.x, pt.x),
        Math.min(startPt.y, pt.y),
        Math.max(startPt.x, pt.x),
        Math.max(startPt.y, pt.y),
      ];
      redrawCanvas();
    };

    const onEnd = () => {
      if (!isDrawing) return;
      isDrawing = false;
      if (previewRect && previewRect[2] - previewRect[0] > 0.02 && previewRect[3] - previewRect[1] > 0.02) {
        const clsName = drawTag === "OK" ? "OK" : document.getElementById("train-defect-class").value;
        boxes.push({
          status_tag: drawTag,
          class_name: clsName,
          bbox: previewRect.map((v) => Number(v.toFixed(4))),
        });
        if (drawTag === "NOK") {
          document.getElementById("train-sample-type").value = "NG";
        }
        renderBoxesList();
      }
      previewRect = null;
      redrawCanvas();
    };

    canvas.addEventListener("mousedown", onStart);
    canvas.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onEnd);
    canvas.addEventListener("touchstart", onStart, { passive: false });
    canvas.addEventListener("touchmove", onMove, { passive: false });
    window.addEventListener("touchend", onEnd);

    document.getElementById("btn-undo-box").addEventListener("click", () => {
      boxes.pop();
      redrawCanvas();
      renderBoxesList();
    });

    document.getElementById("btn-clear-boxes").addEventListener("click", () => {
      boxes = [];
      redrawCanvas();
      renderBoxesList();
    });

    document.getElementById("btn-save-sample").addEventListener("click", saveTrainingSample);
    document.getElementById("btn-start-training").addEventListener("click", startTraining);
    document.getElementById("btn-refresh-samples").addEventListener("click", loadTrainingSamples);
    document.getElementById("btn-refresh-versions")?.addEventListener("click", loadModelVersions);
    document.getElementById("upload-pt-input").addEventListener("change", uploadWeightsFile);

    // Zero-Draw Quick Batch Upload Buttons (OK & NG)
    const bindQuickUpload = (inputId, sampleType) => {
      const el = document.getElementById(inputId);
      if (!el) return;
      el.addEventListener("change", async (e) => {
        const files = Array.from(e.target.files || []);
        e.target.value = "";
        if (!files.length) return;
        QCApp.showToast(`กำลังบันทึกภาพ ${sampleType} จำนวน ${files.length} รูป...`, "info");
        const targetPid = document.getElementById("train-product-id")?.value || "GENERAL";
        let added = 0;
        for (const f of files) {
          try {
            if (usePythonBackend) {
              const fd = new FormData();
              fd.append("file", f);
              fd.append("product_id", targetPid);
              fd.append("sample_type", sampleType);
              fd.append("annotations_json", "[]");
              await QCApp.apiFetch("/api/training/samples", { method: "POST", body: fd });
            } else {
              const compressed = await QCBrowserVision.compressImage(f, 640, 0.78);
              await QCApp.cloudAddTrainingSample({
                product_id: targetPid,
                sample_type: sampleType,
                image_name: f.name || `${sampleType}_${Date.now()}.jpg`,
                image_data_url: compressed.dataUrl,
                image_width: compressed.width,
                image_height: compressed.height,
                annotations: [],
                notes: sampleType === "OK" ? "Reference OK" : "Reference NG",
              });
            }
            added++;
          } catch (err) {
            console.warn("Quick upload skip:", err);
          }
        }
        QCApp.showToast(`เพิ่มรูป ${sampleType} สำเร็จ ${added} รูป (AI จะแยกวัตถุและเรียนรู้ให้เอง)`, "success");
        await Promise.all([loadTrainingSamples(), loadTrainingStatus()]);
      });
    };

    bindQuickUpload("quick-ok-camera", "OK");
    bindQuickUpload("quick-ok-files", "OK");
    bindQuickUpload("quick-ng-camera", "NG");
    bindQuickUpload("quick-ng-files", "NG");

    const btnClearAll = document.getElementById("btn-clear-all-samples");
    if (btnClearAll) {
      btnClearAll.addEventListener("click", async () => {
        if (!confirm("ต้องการล้างภาพตัวอย่างสำหรับเทรนทั้งหมดใช่หรือไม่?")) return;
        const items = usePythonBackend
          ? (await QCApp.apiFetch("/api/training/samples")).items || []
          : await QCApp.cloudListTrainingSamples();
        for (const s of items) {
          if (usePythonBackend) await QCApp.apiFetch(`/api/training/samples/${s.id}`, { method: "DELETE" });
          else await QCApp.cloudDeleteTrainingSample(s.id);
        }
        QCApp.showToast("ล้างชุดภาพตัวอย่างทั้งหมดแล้ว", "success");
        await Promise.all([loadTrainingSamples(), loadTrainingStatus()]);
      });
    }

    drawEmptyCanvas();
  }

  function drawEmptyCanvas() {
    const canvas = document.getElementById("annotator-canvas");
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "16px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("เลือกภาพชิ้นงานด้านบนเพื่อเริ่มวาดกรอบ OK / NOK", canvas.width / 2, canvas.height / 2);
  }

  function redrawCanvas() {
    const canvas = document.getElementById("annotator-canvas");
    const ctx = canvas.getContext("2d");
    if (!loadedImg) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(loadedImg, 0, 0, canvas.width, canvas.height);

    const drawBox = (bbox, tag, label, dashed = false) => {
      const x = bbox[0] * canvas.width;
      const y = bbox[1] * canvas.height;
      const w = (bbox[2] - bbox[0]) * canvas.width;
      const h = (bbox[3] - bbox[1]) * canvas.height;
      const color = tag === "OK" ? "#16a34a" : "#dc2626";

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2, canvas.width / 260);
      if (dashed) ctx.setLineDash([6, 4]);
      ctx.strokeRect(x, y, w, h);

      if (!dashed && label) {
        const text = tag === "OK" ? "OK" : `NOK · ${label}`;
        ctx.font = `bold ${Math.max(12, Math.round(canvas.width / 46))}px Inter, sans-serif`;
        const tw = ctx.measureText(text).width + 14;
        const th = 22;
        const ty = y - th >= 0 ? y - th : y;
        ctx.fillStyle = color;
        ctx.fillRect(x, ty, tw, th);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(text, x + 7, ty + 15);
      }
      ctx.restore();
    };

    boxes.forEach((b) => drawBox(b.bbox, b.status_tag, b.class_name, false));
    if (previewRect) drawBox(previewRect, drawTag, "", true);
  }

  function renderBoxesList() {
    const el = document.getElementById("current-boxes-list");
    if (!boxes.length) {
      el.innerHTML = `<div class="form-hint">ยังไม่ได้วาดกรอบบนภาพ (หากเป็นภาพชิ้นงานปกติ OK สามารถบันทึกทั้งภาพได้ หรือวาดกรอบเขียว OK รอบชิ้นงาน)</div>`;
      return;
    }
    el.innerHTML = boxes
      .map(
        (b, i) => `
        <div class="list-row" style="padding:8px 10px;">
          <span class="badge ${b.status_tag === "OK" ? "badge-ok" : "badge-ng"}">${b.status_tag}</span>
          <div class="list-meta">
            <div class="list-title">${QCApp.escapeHtml(b.class_name)}</div>
          </div>
          <button type="button" class="btn btn-danger-outline btn-sm" onclick="window._removeAnnoBox(${i})">ลบ</button>
        </div>`
      )
      .join("");
  }

  window._removeAnnoBox = (idx) => {
    boxes.splice(idx, 1);
    redrawCanvas();
    renderBoxesList();
  };

  async function saveTrainingSample() {
    const sampleType = document.getElementById("train-sample-type").value;
    const targetPid = document.getElementById("train-product-id")?.value || "GENERAL";

    // Case A: Promoting an existing PENDING_REVIEW feedback sample to VERIFIED Ground Truth!
    if (editingPendingSampleId) {
      const btn = document.getElementById("btn-save-sample");
      btn.disabled = true;
      try {
        if (usePythonBackend) {
          await QCApp.apiFetch(`/api/training/samples/${editingPendingSampleId}/verify`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ sample_type: sampleType, product_id: targetPid, annotations: boxes }),
          });
        } else {
          await QCApp.cloudVerifyTrainingSample(editingPendingSampleId, {
            sample_type: sampleType,
            product_id: targetPid,
            annotations: boxes,
          });
        }
        QCApp.showToast(`ยืนยันภาพเข้า Ground Truth Dataset (${sampleType}) สำเร็จ!`, "success");
        editingPendingSampleId = null;
        loadedImg = null;
        boxes = [];
        drawEmptyCanvas();
        renderBoxesList();
        await Promise.all([loadTrainingSamples(), loadTrainingStatus()]);
      } catch (err) {
        QCApp.showToast(err.message, "error", 5000);
      } finally {
        btn.disabled = false;
      }
      return;
    }

    if (!currentFile) {
      QCApp.showToast("กรุณาเลือกหรือถ่ายภาพก่อนบันทึก", "warning");
      return;
    }
    if (sampleType === "NG" && boxes.length === 0) {
      QCApp.showToast("ภาพ NG ควรวาดกรอบสี่เหลี่ยมสีแดงชี้จุดเสียอย่างน้อย 1 จุด", "warning");
      return;
    }

    const btn = document.getElementById("btn-save-sample");
    btn.disabled = true;
    try {
      if (usePythonBackend) {
        const fd = new FormData();
        fd.append("file", currentFile);
        fd.append("product_id", targetPid);
        fd.append("sample_type", sampleType);
        fd.append("annotations_json", JSON.stringify(boxes));
        await QCApp.apiFetch("/api/training/samples", { method: "POST", body: fd });
        QCApp.showToast("บันทึกภาพตัวอย่างเข้า Ground Truth แล้ว", "success");
      } else {
        const compressed = await QCBrowserVision.compressImage(currentFile, 640, 0.78);
        const { synced } = await QCApp.cloudAddTrainingSample({
          product_id: targetPid,
          sample_type: sampleType,
          dataset_status: "VERIFIED",
          image_name: currentFile.name || `sample_${Date.now()}.jpg`,
          image_data_url: compressed.dataUrl,
          image_width: compressed.width,
          image_height: compressed.height,
          annotations: boxes,
          notes: "Manual Annotated Ground Truth",
        });
        QCApp.showToast(
          synced ? "บันทึกภาพตัวอย่างลง Supabase สำเร็จ" : "บันทึกภาพตัวอย่างแล้ว",
          "success"
        );
      }

      currentFile = null;
      loadedImg = null;
      boxes = [];
      drawEmptyCanvas();
      renderBoxesList();
      await Promise.all([loadTrainingSamples(), loadTrainingStatus()]);
    } catch (err) {
      QCApp.showToast(err.message, "error", 5000);
    } finally {
      btn.disabled = false;
    }
  }

  async function loadTrainingSamples() {
    const wrap = document.getElementById("training-samples-list");
    try {
      let allItems = [];
      if (usePythonBackend) {
        const data = await QCApp.apiFetch("/api/training/samples");
        allItems = data.items || [];
      } else {
        allItems = await QCApp.cloudListTrainingSamples();
      }
      window._cachedTrainingSamples = allItems;

      const isPending = (x) => String(x.dataset_status || "").toUpperCase() === "PENDING_REVIEW" || String(x.notes || "").includes("[PENDING_REVIEW]");
      const pendingItems = allItems.filter(isPending);
      const items = allItems.filter((x) => !isPending(x));

      // Render Pending Feedback Queue (strictly separated from Ground Truth!)
      const pendingBadge = document.getElementById("pending-count-badge");
      const pendingWrap = document.getElementById("pending-samples-list");
      if (pendingBadge) pendingBadge.textContent = `${pendingItems.length} รอตรวจ`;
      if (pendingWrap) {
        if (!pendingItems.length) {
          pendingWrap.innerHTML = `<div class="form-hint">ไม่มีภาพรอตรวจสอบ — กด "ส่งเข้า Training Center" จากหน้า Inspect หรือ Result เพื่อส่งภาพมาตรวจยืนยัน</div>`;
        } else {
          pendingWrap.innerHTML = pendingItems
            .map((s) => {
              const thumbSrc = QCApp.mediaUrl(s.image_url || s.image_data_url || "");
              const preCnt = (s.ai_pre_annotations || s.annotations || []).length;
              return `
                <div class="list-row">
                  ${thumbSrc ? `<img class="list-thumb" src="${QCApp.escapeHtml(thumbSrc)}" alt="Pending" />` : `<div class="list-thumb">IMG</div>`}
                  <div class="list-meta">
                    <div class="list-title">${QCApp.escapeHtml(s.product_id || "GENERAL")} · ${QCApp.escapeHtml(s.sample_type)} <span class="badge badge-review">PENDING_REVIEW</span></div>
                    <div class="list-sub">มุม: ${QCApp.escapeHtml(s.camera_angle || "Front")} · AI Pre-Boxes: ${preCnt} · ${QCApp.escapeHtml(s.source_inspection_code || `#${s.id}`)}</div>
                  </div>
                  <button type="button" class="btn btn-primary btn-sm" onclick="window._reviewPendingSample('${s.id}')">ตรวจ/แก้กรอบ</button>
                  <button type="button" class="btn btn-ok btn-sm" onclick="window._quickVerifyPending('${s.id}','OK')">ยืนยัน OK</button>
                  <button type="button" class="btn btn-danger-outline btn-sm" onclick="window._deleteSample('${s.id}')">ลบ</button>
                </div>`;
            })
            .join("");
        }
      }

      const minImgs = Math.min(10, Number(document.getElementById("set-min-train")?.value || 10));
      const count = items.length;
      const okCount = items.filter((x) => String(x.sample_type || "").toUpperCase() === "OK").length;
      const ngCount = count - okCount;
      const pct = Math.min(100, Math.round((count / Math.max(1, minImgs)) * 100));

      const okBadge = document.getElementById("ok-sample-count");
      const ngBadge = document.getElementById("ng-sample-count");
      if (okBadge) okBadge.textContent = `${okCount} รูป`;
      if (ngBadge) ngBadge.textContent = `${ngCount} รูป`;

      document.getElementById("train-sample-progress").style.width = `${pct}%`;
      const badge = document.getElementById("train-count-badge");
      badge.textContent = `${count} ภาพ (OK ${okCount} · NG ${ngCount})`;
      badge.className = `badge ${okCount >= 3 ? "badge-ok" : "badge-review"}`;

      if (!items.length) {
        wrap.innerHTML = `<div class="form-hint">ยังไม่มีภาพตัวอย่าง — กดปุ่ม "ถ่ายรูป OK" หรือ "เลือกหลายรูป OK" ด้านบนได้เลย ไม่ต้องลากกรอบเอง</div>`;
        return;
      }

      wrap.innerHTML = items
        .map((s) => {
          const annos = Array.isArray(s.annotations) ? s.annotations : [];
          const okN = annos.filter((a) => a.status_tag === "OK").length;
          const ngN = annos.filter((a) => a.status_tag !== "OK").length;
          const thumbSrc = QCApp.mediaUrl(s.image_url || s.image_data_url || "");
          const thumbHtml = thumbSrc
            ? `<img class="list-thumb" src="${QCApp.escapeHtml(thumbSrc)}" alt="Sample" />`
            : `<div class="list-thumb" style="display:flex;align-items:center;justify-content:center;font-size:11px;color:var(--text-muted);">IMG</div>`;
          const isPrimary = Boolean(s.is_primary || String(s.notes || "").includes("[PRIMARY]"));
          const isOkSample = String(s.sample_type || "").toUpperCase() === "OK";
          const primaryBtn = isOkSample
            ? `<button type="button" class="btn ${isPrimary ? "btn-ok" : "btn-secondary"} btn-sm" onclick="window._setPrimarySample('${s.id}','${QCApp.escapeHtml(s.product_id || "GENERAL")}')">${isPrimary ? "★ หลัก" : "ตั้งหลัก"}</button>`
            : "";
          return `
            <div class="list-row">
              ${thumbHtml}
              <div class="list-meta">
                <div class="list-title">${QCApp.escapeHtml(s.product_id || "GENERAL")} · ${QCApp.escapeHtml(s.sample_type)}${isPrimary ? " (Primary)" : ""}</div>
                <div class="list-sub">Sample #${s.id} · ${s.image_width || 0}×${s.image_height || 0}</div>
              </div>
              ${primaryBtn}
              <button type="button" class="btn btn-danger-outline btn-sm" onclick="window._deleteSample('${s.id}')">ลบ</button>
            </div>`;
        })
        .join("");
    } catch {
      wrap.innerHTML = `<div class="form-hint">ไม่สามารถโหลดชุดภาพเทรนได้</div>`;
    }
  }

  window._reviewPendingSample = (id) => {
    const s = (window._cachedTrainingSamples || []).find((x) => String(x.id) === String(id));
    if (!s) return;
    editingPendingSampleId = s.id;
    currentFile = null;
    const detailsEl = document.querySelector("#panel-train details");
    if (detailsEl) detailsEl.open = true;
    const pidSel = document.getElementById("train-product-id");
    if (pidSel && s.product_id) pidSel.value = s.product_id;
    document.getElementById("train-sample-type").value = s.sample_type === "OK" ? "OK" : "NG";

    const preBoxes = (s.ai_pre_annotations && s.ai_pre_annotations.length ? s.ai_pre_annotations : s.annotations) || [];
    boxes = preBoxes.map((b) => ({
      status_tag: b.status_tag || "NOK",
      class_name: QCApp.normalizeDefectCode(b.class_name || b.type || "OTHER_DEFECT"),
      bbox: b.bbox || b.proposed_bbox || [0.2, 0.2, 0.5, 0.5],
      source: b.source || "ai_vision_proposal",
    }));

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      loadedImg = img;
      const canvas = document.getElementById("annotator-canvas");
      const maxW = 900;
      const scale = img.width > maxW ? maxW / img.width : 1;
      canvas.width = Math.round(img.width * scale);
      canvas.height = Math.round(img.height * scale);
      redrawCanvas();
      renderBoxesList();
      document.getElementById("annotator-hint").textContent =
        `กำลังตรวจยืนยันภาพ #${s.id} (โหลด AI Pre-Annotations ${boxes.length} กรอบ) — แก้ไขกรอบ/ประเภทแล้วกด 'บันทึกภาพพร้อมกรอบ' เพื่อยืนยันเข้า Ground Truth`;
      canvas.scrollIntoView({ behavior: "smooth", block: "center" });
    };
    img.src = QCApp.mediaUrl(s.image_url || s.image_data_url || "");
  };

  window._quickVerifyPending = async (id, verifiedType) => {
    const s = (window._cachedTrainingSamples || []).find((x) => String(x.id) === String(id));
    if (!s) return;
    try {
      if (usePythonBackend) {
        await QCApp.apiFetch(`/api/training/samples/${id}/verify`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sample_type: verifiedType, product_id: s.product_id || "GENERAL", annotations: s.annotations || [] }),
        });
      } else {
        await QCApp.cloudVerifyTrainingSample(id, { sample_type: verifiedType, product_id: s.product_id || "GENERAL", annotations: s.annotations || [] });
      }
      QCApp.showToast(`ยืนยันภาพ #${id} เป็น ${verifiedType} เข้า Ground Truth Dataset แล้ว`, "success");
      await Promise.all([loadTrainingSamples(), loadTrainingStatus()]);
    } catch (err) {
      QCApp.showToast(err.message, "error");
    }
  };

  async function loadModelVersions() {
    const wrap = document.getElementById("model-versions-list");
    if (!wrap) return;
    try {
      const items = usePythonBackend
        ? (await QCApp.apiFetch("/api/models/versions")).items || []
        : QCApp.cloudListModelVersions();
      window._cachedModelVersions = items;
      if (!items.length) {
        wrap.innerHTML = `<div class="form-hint">ยังไม่มีประวัติเวอร์ชันโมเดล — กดเทรน AI ด้านบนเพื่อสร้างเวอร์ชันแรก</div>`;
        return;
      }
      wrap.innerHTML = items
        .map((m) => {
          const vm = m.validation_metrics || {};
          const metricLine = vm.f1 != null
            ? `Val: F1 ${(vm.f1 * 100).toFixed(1)}% · Prec ${(vm.precision * 100).toFixed(1)}% · Rec ${(vm.recall * 100).toFixed(1)}% · FPR ${(vm.fpr * 100).toFixed(1)}% · mAP ${vm.map_50 || "N/A"}`
            : "ยังไม่ได้รัน Validation";
          const statusBadge = m.is_active
            ? `<span class="badge badge-ok">ACTIVE · APPROVED</span>`
            : m.approval_status === "CANDIDATE"
            ? `<span class="badge badge-review">CANDIDATE</span>`
            : `<span class="badge badge-neutral">ARCHIVED</span>`;
          const actionBtn = m.is_active
            ? ""
            : m.approval_status === "CANDIDATE"
            ? `<button type="button" class="btn btn-ok btn-sm" onclick="window._approveModel('${QCApp.escapeHtml(m.model_id)}')">Approve</button>`
            : `<button type="button" class="btn btn-secondary btn-sm" onclick="window._rollbackModel('${QCApp.escapeHtml(m.model_id)}')">Rollback</button>`;
          return `
            <div class="list-row">
              <div class="list-meta">
                <div class="list-title">${QCApp.escapeHtml(m.product_id)} · ${QCApp.escapeHtml(m.model_type.toUpperCase())} ${QCApp.escapeHtml(m.version)} ${statusBadge}</div>
                <div class="list-sub">ID: ${QCApp.escapeHtml(m.model_id)} · Dataset: ${QCApp.escapeHtml(m.dataset_version || "-")} · ${QCApp.formatDateTime(m.created_at)}</div>
                <div class="list-sub">${QCApp.escapeHtml(metricLine)}</div>
              </div>
              ${actionBtn}
            </div>`;
        })
        .join("");
    } catch {
      wrap.innerHTML = `<div class="form-hint">ไม่สามารถโหลดรายการ Model Versions ได้</div>`;
    }
  }

  window._approveModel = async (modelId) => {
    try {
      if (usePythonBackend) {
        await QCApp.apiFetch(`/api/models/versions/${encodeURIComponent(modelId)}/approve`, { method: "POST" });
      } else {
        await QCApp.cloudApproveModelVersion(modelId);
      }
      QCApp.showToast(`อนุมัติและเปิดใช้งานโมเดล ${modelId} แล้ว`, "success");
      await Promise.all([loadModelVersions(), loadTrainingStatus()]);
      QCLayout.refreshStatusPills();
    } catch (err) {
      QCApp.showToast(err.message, "error");
    }
  };

  window._rollbackModel = async (modelId) => {
    if (!confirm(`ต้องการ Rollback กลับไปใช้โมเดล ${modelId} ใช่หรือไม่?`)) return;
    try {
      if (usePythonBackend) {
        await QCApp.apiFetch(`/api/models/versions/${encodeURIComponent(modelId)}/rollback`, { method: "POST" });
      } else {
        await QCApp.cloudApproveModelVersion(modelId);
      }
      QCApp.showToast(`Rollback กลับไปใช้โมเดล ${modelId} สำเร็จ`, "success");
      await Promise.all([loadModelVersions(), loadTrainingStatus()]);
      QCLayout.refreshStatusPills();
    } catch (err) {
      QCApp.showToast(err.message, "error");
    }
  };

  window._setPrimarySample = async (id, pid) => {
    try {
      if (usePythonBackend) {
        await QCApp.apiFetch(`/api/training/samples/${id}`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ annotations: [], notes: "[PRIMARY] Primary Reference OK" }),
        });
      } else {
        await QCApp.cloudSetPrimarySample(id, pid);
      }
      QCApp.showToast("ตั้งเป็นภาพอ้างอิงหลัก (Primary Reference) แล้ว", "success");
      await loadTrainingSamples();
    } catch (err) {
      QCApp.showToast(err.message, "error");
    }
  };

  window._deleteSample = async (id) => {
    try {
      if (usePythonBackend) {
        await QCApp.apiFetch(`/api/training/samples/${id}`, { method: "DELETE" });
      } else {
        await QCApp.cloudDeleteTrainingSample(id);
      }
      QCApp.showToast("ลบภาพตัวอย่างแล้ว", "success");
      await Promise.all([loadTrainingSamples(), loadTrainingStatus()]);
    } catch (err) {
      QCApp.showToast(err.message, "error");
    }
  };

  async function startTraining() {
    const epochs = Number(document.getElementById("train-epochs").value || 25);
    const runYolo = document.getElementById("toggle-run-yolo").checked;

    const targetPid = document.getElementById("train-product-id")?.value || "GENERAL";

    if (usePythonBackend) {
      try {
        const res = await QCApp.apiFetch("/api/training/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ product_id: targetPid, epochs, run_yolo: runYolo }),
        });
        if (!res.started) {
          QCApp.showToast(res.message || "ยังไม่สามารถเริ่มเทรนได้", "warning", 4500);
          return;
        }
        QCApp.showToast(res.message, "success");
        pollTrainingStatus();
      } catch (err) {
        QCApp.showToast(err.message, "error", 5000);
      }
      return;
    }

    // Standalone Vercel + Supabase Cloud Auto-Training (PatchCore v4 Per-Product Calibration)
    const samples = await QCApp.cloudListTrainingSamples();
    const okSamples = samples.filter((s) => String(s.sample_type || "").toUpperCase() === "OK");
    if (okSamples.length < 2) {
      QCApp.showToast(`กรุณาเพิ่มรูปสินค้าปกติ (OK) อย่างน้อย 2 รูป (แนะนำ 5–10 รูปหลายมุม/แสง) เพื่อให้ AI เรียนรู้สินค้าที่สมบูรณ์`, "warning", 5000);
      return;
    }

    const btn = document.getElementById("btn-start-training");
    btn.disabled = true;
    try {
      updateTrainingUI({
        status: "running",
        progress: 10,
        stage: `Loading MobileNet v2 PatchCore v4 (${targetPid})`,
        message: `AI กำลังสกัด Embeddings + 5-Metric Shape + Calibration จากภาพ ${samples.length} ภาพ...`,
      });

      const model = await QCBrowserVision.trainFromSamples(
        samples,
        (pct, msg) => {
          updateTrainingUI({
            status: "running",
            progress: pct,
            stage: `AI Auto-Training PatchCore v4 (${targetPid})`,
            message: msg,
          });
        },
        targetPid
      );

      const regVer = await QCApp.cloudRegisterModelVersion(model, {
        productId: targetPid,
        modelType: "patchcore",
        datasetVersion: `ds-${model.ok_count}ok-${model.ng_count}ng`,
        trainingParams: { engine: model.engine, grid_n: model.grid_n, ok_count: model.ok_count, ng_count: model.ng_count },
      });
      updateTrainingUI({
        status: "completed",
        progress: 100,
        stage: `PatchCore v4 ${regVer.version} (${regVer.approval_status})`,
        message: `เรียนรู้สำเร็จจาก OK ${model.ok_count} รูป / NG ${model.ng_count} รูป · Base Mean=${model.calibration.ok_global_mean} / Max=${model.calibration.ok_global_max} / Std=${model.calibration.ok_global_std} · Th=${model.calibration.global_threshold} · ${
          regVer.approval_status === "CANDIDATE"
            ? "บันทึกเป็น CANDIDATE (ไม่ทับโมเดลใช้งานจริง — กด Approve ในส่วน Model Versions หลังตรวจ Validation)"
            : "เปิดใช้งานเป็น Active Model แล้ว"
        }`,
      });
      await loadModelVersions();
      QCApp.showToast(`เทรน PatchCore ${regVer.version} (${regVer.approval_status}) สำเร็จ`, "success", 4500);
      QCLayout.refreshStatusPills();
    } catch (err) {
      updateTrainingUI({ status: "failed", progress: 0, stage: "Failed", message: err.message });
      QCApp.showToast(err.message, "error", 5000);
    } finally {
      btn.disabled = false;
    }
  }

  async function loadTrainingStatus() {
    if (usePythonBackend) {
      try {
        const st = await QCApp.apiFetch("/api/training/status");
        updateTrainingUI(st);
        if (st.status === "running") pollTrainingStatus();
        return;
      } catch {
        // fall through
      }
    }

    const model = await QCApp.cloudGetBrowserModel();
    const ready = Boolean(model && model.version === "patchcore-v4" && model.ok_tile_banks?.length);
    const needsUpgrade = Boolean(model && model.version === "patchcore-v3" && model.ok_tile_banks?.length);
    const cal = model?.calibration || {};
    const sb = model?.shape_baseline;
    const baseInfo = ready
      ? ` · OK Baseline Max: ${cal.ok_global_max ?? "-"} · Threshold: ${cal.global_threshold ?? "-"}${sb ? ` · OK Aspect Ratio: ${sb.ar_mean}` : ""}`
      : "";
    updateTrainingUI({
      status: "idle",
      yolo_ready: false,
      reference_ready: ready,
      message: ready
        ? `AI MobileNet v2 PatchCore v4 พร้อมใช้งานแล้ว (OK ${model.ok_count} รูป / NG ${model.ng_count} รูป${baseInfo})`
        : needsUpgrade
        ? "พบโมเดลเวอร์ชันเก่า (patchcore-v3) — กดปุ่ม 'ให้ AI เรียนรู้เองอัตโนมัติ' 1 ครั้งเพื่ออัปเกรดเป็น v4 (คำนวณ Raw Distance + Aspect Ratio ไม่ clamp 0/1)"
        : "เพิ่มรูปสินค้าปกติ (OK) อย่างน้อย 2–10 รูปด้านบน (ไม่ต้องลากกรอบเอง) แล้วกด 'ให้ AI เรียนรู้เองอัตโนมัติ'",
    });
  }

  function pollTrainingStatus() {
    if (trainPollTimer) clearInterval(trainPollTimer);
    trainPollTimer = setInterval(async () => {
      try {
        const st = await QCApp.apiFetch("/api/training/status");
        updateTrainingUI(st);
        if (st.status !== "running") {
          clearInterval(trainPollTimer);
          trainPollTimer = null;
          QCLayout.refreshStatusPills();
          await loadSettings();
        }
      } catch {
        clearInterval(trainPollTimer);
        trainPollTimer = null;
      }
    }, 2000);
  }

  function updateTrainingUI(st) {
    const box = document.getElementById("train-status-box");
    const stage = document.getElementById("train-status-stage");
    const msg = document.getElementById("train-status-msg");
    const barWrap = document.getElementById("train-job-bar-wrap");
    const bar = document.getElementById("train-job-bar");

    if (st.status === "running") {
      box.className = "alert alert-info";
      stage.textContent = `กำลังเทรน (${st.progress}%) — ${st.stage}`;
      msg.textContent = st.message;
      barWrap.classList.remove("hidden");
      bar.style.width = `${st.progress}%`;
    } else if (st.status === "completed" || st.status === "completed_reference_only") {
      box.className = "alert alert-success";
      stage.textContent = `เทรนเสร็จสมบูรณ์ — ${st.stage}`;
      msg.textContent = st.message;
      barWrap.classList.add("hidden");
    } else if (st.status === "failed") {
      box.className = "alert alert-danger";
      stage.textContent = "การเทรนไม่สำเร็จ";
      msg.textContent = st.message;
      barWrap.classList.add("hidden");
    } else {
      const readyLabel = st.patchcore_ready
        ? "PatchCore (wide_resnet50_2 · anomalib) พร้อมใช้งาน"
        : st.yolo_ready
        ? "YOLO best.pt พร้อมใช้งาน"
        : st.reference_ready
        ? "PatchCore Mobile พร้อมใช้งาน (Supabase)"
        : "ยังไม่ได้เทรนโมเดล";
      box.className = st.patchcore_ready || st.yolo_ready || st.reference_ready ? "alert alert-success" : "alert alert-info";
      stage.textContent = `สถานะโมเดล: ${readyLabel}`;
      msg.textContent = st.message;
      barWrap.classList.add("hidden");
    }
  }

  async function uploadWeightsFile(e) {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    if (!usePythonBackend) {
      QCApp.showToast("ไฟล์ .pt ของ YOLO ใช้ได้เมื่อเชื่อมต่อ Python Backend — บน Vercel ให้ใช้ปุ่ม 'เทรนโมเดล 10 ภาพ' ด้านบนแทนครับ", "warning", 5500);
      e.target.value = "";
      return;
    }
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await QCApp.apiFetch("/api/models/upload", { method: "POST", body: fd });
      QCApp.showToast(`อัปโหลดโมเดล ${res.name} (${res.size_mb} MB) สำเร็จ`, "success");
      await loadSettings();
      QCLayout.refreshStatusPills();
    } catch (err) {
      QCApp.showToast(err.message, "error", 5000);
    }
    e.target.value = "";
  }

  // ------------------------------------------------------------------
  // PRODUCTS CRUD (Dual-Mode: FastAPI or Supabase Cloud)
  // ------------------------------------------------------------------
  function bindProductsForm() {
    document.getElementById("product-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const dbId = document.getElementById("prod-db-id").value;
      const critZonesRaw = (document.getElementById("prod-critical-zones")?.value || "").split(",").map((s) => s.trim()).filter(Boolean);
      const defCritRaw = (document.getElementById("prod-defect-criteria")?.value || "").split(",").map((s) => QCApp.normalizeDefectCode(s)).filter(Boolean);
      const payload = {
        product_id: document.getElementById("prod-id").value.trim(),
        part_number: document.getElementById("prod-part").value.trim(),
        product_name: document.getElementById("prod-name").value.trim(),
        product_category: document.getElementById("prod-category")?.value || "GENERAL",
        material: document.getElementById("prod-material").value.trim(),
        work_order: document.getElementById("prod-wo").value.trim(),
        standard_width_mm: parseFloatOrNull(document.getElementById("prod-width").value),
        standard_height_mm: parseFloatOrNull(document.getElementById("prod-height").value),
        tolerance_mm: parseFloat(document.getElementById("prod-tol").value || "2.0"),
        pixels_per_mm: parseFloat(document.getElementById("prod-ppm").value || "0"),
        defect_only_mode: document.getElementById("prod-defect-only").checked,
        critical_zones: critZonesRaw.map((name) => ({ name })),
        defect_criteria: defCritRaw,
        calibration: {
          patchcore_threshold: parseFloat(document.getElementById("prod-pc-thresh")?.value || "1.25"),
          shape_ar_tolerance: parseFloat(document.getElementById("prod-ar-tol")?.value || "24") / 100.0,
        },
      };
      try {
        if (usePythonBackend) {
          if (dbId) {
            await QCApp.apiFetch(`/api/products/${dbId}`, {
              method: "PUT",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(payload),
            });
          } else {
            await QCApp.apiFetch("/api/products", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(payload),
            });
          }
        } else {
          await QCApp.cloudSaveProduct(payload, dbId || null);
        }
        QCApp.showToast("บันทึกมาตรฐานชิ้นงานสำเร็จ", "success");
        resetProductForm();
        await loadProducts();
      } catch (err) {
        QCApp.showToast(err.message, "error");
      }
    });

    document.getElementById("btn-prod-reset").addEventListener("click", resetProductForm);
  }

  function resetProductForm() {
    document.getElementById("product-form").reset();
    document.getElementById("prod-db-id").value = "";
    document.getElementById("prod-tol").value = "2.0";
    document.getElementById("prod-ppm").value = "0";
    document.getElementById("prod-defect-only").checked = true;
  }

  function parseFloatOrNull(v) {
    const n = parseFloat(v);
    return Number.isFinite(n) ? n : null;
  }

  async function loadProducts() {
    const list = document.getElementById("products-list");
    try {
      let items = [];
      if (usePythonBackend) {
        const data = await QCApp.apiFetch("/api/products");
        items = data.items || [];
      } else {
        items = await QCApp.cloudListProducts();
      }
      window._cachedProducts = items;
      // Populate Product ID dropdowns in Train & Validation tabs
      const optHtml =
        `<option value="GENERAL">GENERAL (ค่าเริ่มต้นทุกสินค้า)</option>` +
        items.map((p) => `<option value="${QCApp.escapeHtml(p.product_id)}">${QCApp.escapeHtml(p.product_id)} — ${QCApp.escapeHtml(p.product_name)}</option>`).join("");
      const trainSel = document.getElementById("train-product-id");
      const valSel = document.getElementById("val-product-id");
      if (trainSel) trainSel.innerHTML = optHtml;
      if (valSel) valSel.innerHTML = optHtml;

      if (!items.length) {
        list.innerHTML = `<div class="form-hint">ยังไม่มีมาตรฐานชิ้นงาน — เพิ่มมาตรฐานใหม่ด้านบน</div>`;
        return;
      }
      list.innerHTML = items
        .map(
          (p) => `
          <div class="list-row">
            <div class="list-meta">
              <div class="list-title">${QCApp.escapeHtml(p.product_id)} · ${QCApp.escapeHtml(p.product_name)}</div>
              <div class="list-sub">
                PN: ${QCApp.escapeHtml(p.part_number || "-")} · Material: ${QCApp.escapeHtml(p.material || "-")} ·
                ${p.defect_only_mode !== false ? "Defect-Only Mode" : `Std: ${p.standard_width_mm ?? "-"}×${p.standard_height_mm ?? "-"} mm (±${p.tolerance_mm} mm)`}
              </div>
            </div>
            <button type="button" class="btn btn-secondary btn-sm" onclick="window._editProduct('${p.id}')">แก้ไข</button>
            <button type="button" class="btn btn-danger-outline btn-sm" onclick="window._deleteProduct('${p.id}')">ลบ</button>
          </div>`
        )
        .join("");
    } catch {
      list.innerHTML = `<div class="form-hint">ไม่สามารถโหลดรายการมาตรฐานชิ้นงานได้</div>`;
    }
  }

  window._editProduct = (id) => {
    const p = (window._cachedProducts || []).find((x) => String(x.id) === String(id));
    if (!p) return;
    document.getElementById("prod-db-id").value = p.id;
    document.getElementById("prod-id").value = p.product_id || "";
    document.getElementById("prod-part").value = p.part_number || "";
    document.getElementById("prod-name").value = p.product_name || "";
    if (document.getElementById("prod-category")) document.getElementById("prod-category").value = p.product_category || "GENERAL";
    document.getElementById("prod-material").value = p.material || "";
    document.getElementById("prod-wo").value = p.work_order || "";
    document.getElementById("prod-width").value = p.standard_width_mm ?? "";
    document.getElementById("prod-height").value = p.standard_height_mm ?? "";
    document.getElementById("prod-tol").value = p.tolerance_mm ?? 2.0;
    document.getElementById("prod-ppm").value = p.pixels_per_mm ?? 0;
    document.getElementById("prod-defect-only").checked = Boolean(p.defect_only_mode ?? true);
    if (document.getElementById("prod-pc-thresh")) document.getElementById("prod-pc-thresh").value = p.calibration?.patchcore_threshold ?? 1.25;
    if (document.getElementById("prod-ar-tol")) document.getElementById("prod-ar-tol").value = Math.round(((p.calibration?.shape_ar_tolerance ?? 0.24) * 100));
    if (document.getElementById("prod-critical-zones")) document.getElementById("prod-critical-zones").value = (p.critical_zones || []).map((z) => z.name || z).join(", ");
    if (document.getElementById("prod-defect-criteria")) document.getElementById("prod-defect-criteria").value = (p.defect_criteria || []).join(", ");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  window._deleteProduct = async (id) => {
    try {
      if (usePythonBackend) {
        await QCApp.apiFetch(`/api/products/${id}`, { method: "DELETE" });
      } else {
        await QCApp.cloudDeleteProduct(id);
      }
      QCApp.showToast("ลบมาตรฐานชิ้นงานแล้ว", "success");
      await loadProducts();
    } catch (err) {
      QCApp.showToast(err.message, "error");
    }
  };

  // ------------------------------------------------------------------
  // VISION & SYSTEM SETTINGS
  // ------------------------------------------------------------------
  function bindSettingsForm() {
    const pcThresh = document.getElementById("set-patchcore-thresh");
    const conf = document.getElementById("set-conf");
    const iou = document.getElementById("set-iou");
    if (pcThresh) {
      pcThresh.addEventListener("input", () => {
        const lbl = document.getElementById("lbl-patchcore-thresh");
        if (lbl) lbl.textContent = `${Number(pcThresh.value).toFixed(2)}×`;
      });
    }
    conf.addEventListener("input", () => (document.getElementById("lbl-conf").textContent = conf.value));
    iou.addEventListener("input", () => (document.getElementById("lbl-iou").textContent = iou.value));

    document.getElementById("settings-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const classes = document
        .getElementById("set-defect-classes")
        .value.split(",")
        .map((s) => s.trim())
        .filter(Boolean);

      const settings = {
        inspection_mode: document.getElementById("set-inspection-mode")?.value || "auto",
        active_model: document.getElementById("set-active-model").value,
        yolo_imgsz: document.getElementById("set-yolo-imgsz")?.value || "640",
        patchcore_imgsz: document.getElementById("set-patchcore-imgsz")?.value || "256",
        patchcore_threshold: pcThresh ? pcThresh.value : "0.45",
        use_foreground_isolation: document.getElementById("set-fg-iso-default")?.value || "true",
        min_training_images: document.getElementById("set-min-train").value,
        confidence_threshold: conf.value,
        iou_threshold: iou.value,
        defect_classes: classes,
        opencv_canny_low: document.getElementById("set-canny-low").value,
        opencv_canny_high: document.getElementById("set-canny-high").value,
        opencv_min_area: document.getElementById("set-min-area").value,
        opencv_anomaly_sensitivity: document.getElementById("set-sensitivity").value,
        default_tolerance_mm: document.getElementById("set-tol").value,
        default_pixels_per_mm: document.getElementById("set-ppm").value,
        camera_facing_mode: document.getElementById("set-camera-mode").value,
        camera_resolution: document.getElementById("set-camera-res").value,
      };
      try {
        if (usePythonBackend) {
          await QCApp.apiFetch("/api/settings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ settings }),
          });
        } else {
          await QCApp.cloudSaveSettings(settings);
        }
        QCApp.showToast("บันทึกการตั้งค่าระบบสำเร็จ", "success");
        await loadSettings();
        QCLayout.refreshStatusPills();
      } catch (err) {
        QCApp.showToast(err.message, "error");
      }
    });
  }

  async function loadSettings() {
    try {
      const data = usePythonBackend ? await QCApp.apiFetch("/api/settings") : await QCApp.cloudGetSettings();
      const s = data.settings || {};
      const models = data.models || [];
      const modelSel = document.getElementById("set-active-model");
      modelSel.innerHTML = `<option value="best.pt">best.pt (Custom Trained)</option>`;
      models.forEach((m) => {
        if (m.name !== "best.pt") {
          const opt = document.createElement("option");
          opt.value = m.name;
          opt.textContent = `${m.name} (${m.size_mb} MB)`;
          modelSel.appendChild(opt);
        }
      });
      if (document.getElementById("set-inspection-mode")) document.getElementById("set-inspection-mode").value = s.inspection_mode || "auto";
      modelSel.value = s.active_model || "best.pt";
      if (document.getElementById("set-yolo-imgsz")) document.getElementById("set-yolo-imgsz").value = s.yolo_imgsz || "640";
      if (document.getElementById("set-patchcore-imgsz")) document.getElementById("set-patchcore-imgsz").value = s.patchcore_imgsz || "256";
      if (document.getElementById("set-fg-iso-default")) document.getElementById("set-fg-iso-default").value = s.use_foreground_isolation || "true";
      document.getElementById("set-min-train").value = s.min_training_images || "10";
      if (document.getElementById("set-patchcore-thresh")) {
        const rawPt = Number(s.patchcore_threshold || 1.25);
        const ptVal = rawPt >= 0.85 && rawPt <= 2.0 ? rawPt : 1.25;
        document.getElementById("set-patchcore-thresh").value = ptVal.toFixed(2);
        const lbl = document.getElementById("lbl-patchcore-thresh");
        if (lbl) lbl.textContent = `${ptVal.toFixed(2)}×`;
      }
      document.getElementById("set-conf").value = s.confidence_threshold || "0.35";
      document.getElementById("lbl-conf").textContent = s.confidence_threshold || "0.35";
      document.getElementById("set-iou").value = s.iou_threshold || "0.45";
      document.getElementById("lbl-iou").textContent = s.iou_threshold || "0.45";
      document.getElementById("set-defect-classes").value = (data.defect_classes || []).join(", ");
      document.getElementById("set-canny-low").value = s.opencv_canny_low || "60";
      document.getElementById("set-canny-high").value = s.opencv_canny_high || "160";
      document.getElementById("set-min-area").value = s.opencv_min_area || "120";
      document.getElementById("set-sensitivity").value = s.opencv_anomaly_sensitivity || "0.55";
      document.getElementById("set-tol").value = s.default_tolerance_mm || "2.0";
      document.getElementById("set-ppm").value = s.default_pixels_per_mm || "0";
      document.getElementById("set-camera-mode").value = s.camera_facing_mode || "environment";
      document.getElementById("set-camera-res").value = s.camera_resolution || "1280x720";

      if (data.defect_classes && data.defect_classes.length) {
        const clsSel = document.getElementById("train-defect-class");
        clsSel.innerHTML = data.defect_classes
          .map((c) => `<option value="${QCApp.escapeHtml(c)}">${QCApp.escapeHtml(c)}</option>`)
          .join("");
      }
    } catch {
      // ignore
    }
  }

  // ------------------------------------------------------------------
  // MODEL VALIDATION TAB (HOLD-OUT DATASET + CONFUSION MATRIX + METRICS)
  // NEVER mutates or updates training baseline!
  // ------------------------------------------------------------------
  let valOkFiles = [];
  let valNgFiles = [];

  function bindValidationTab() {
    const okInput = document.getElementById("val-ok-files");
    const ngInput = document.getElementById("val-ng-files");
    const runBtn = document.getElementById("btn-run-validation");
    const clrBtn = document.getElementById("btn-clear-validation");
    if (!okInput || !ngInput || !runBtn) return;

    okInput.addEventListener("change", (e) => {
      valOkFiles.push(...Array.from(e.target.files || []));
      document.getElementById("val-ok-count").textContent = valOkFiles.length;
      e.target.value = "";
    });
    ngInput.addEventListener("change", (e) => {
      valNgFiles.push(...Array.from(e.target.files || []));
      document.getElementById("val-ng-count").textContent = valNgFiles.length;
      e.target.value = "";
    });
    clrBtn?.addEventListener("click", () => {
      valOkFiles = [];
      valNgFiles = [];
      document.getElementById("val-ok-count").textContent = "0";
      document.getElementById("val-ng-count").textContent = "0";
      document.getElementById("val-results-wrap")?.classList.add("hidden");
    });

    runBtn.addEventListener("click", async () => {
      const allCases = [
        ...valOkFiles.map((f) => ({ file: f, groundTruth: "OK" })),
        ...valNgFiles.map((f) => ({ file: f, groundTruth: "NG" })),
      ];
      if (!allCases.length) {
        QCApp.showToast("กรุณาเลือกภาพทดสอบ OK หรือ NG อย่างน้อย 1 ภาพ", "warning");
        return;
      }

      const pid = document.getElementById("val-product-id")?.value || "GENERAL";
      runBtn.disabled = true;
      const origHtml = runBtn.innerHTML;
      const rows = [];

      try {
        const [modelStore, settingsBundle, trainingSamples] = await Promise.all([
          QCApp.cloudGetBrowserModel(),
          QCApp.cloudGetSettings(),
          QCApp.cloudListTrainingSamples(),
        ]);
        const prodStd = (window._cachedProducts || []).find((p) => p.product_id === pid) || null;

        for (let i = 0; i < allCases.length; i++) {
          const item = allCases[i];
          runBtn.innerHTML = `<span class="spinner"></span><span>กำลังทดสอบภาพ ${i + 1}/${allCases.length} (${item.groundTruth})...</span>`;
          let res = null;
          if (usePythonBackend) {
            const fd = new FormData();
            fd.append("file", item.file);
            fd.append("product_id", pid === "GENERAL" ? "" : pid);
            fd.append("defect_only_mode", "true");
            res = await QCApp.apiFetch("/api/inspection/run", { method: "POST", body: fd });
          } else {
            res = await QCBrowserVision.inspectImage(
              item.file,
              { product_id: pid === "GENERAL" ? "" : pid, product_name: prodStd?.product_name || "" },
              prodStd,
              modelStore,
              settingsBundle,
              true,
              trainingSamples,
              true
            );
          }
          rows.push({
            name: item.file.name,
            gt: item.groundTruth,
            pred: res.decision,
            score: res.score,
            threshold: res.threshold,
            ratio: res.baseline?.baseline_ratio ?? null,
            aiJudge: res.ai_vision_judge?.assessment || "N/A",
            reason: res.decision_reason || "",
          });
        }

        // Confusion Matrix (Positive = NG, Negative = OK; REVIEW counted transparently)
        let tp = 0, tn = 0, fp = 0, fn = 0, revOk = 0, revNg = 0;
        for (const r of rows) {
          if (r.gt === "NG") {
            if (r.pred === "NG") tp++;
            else if (r.pred === "OK") fn++;
            else revNg++;
          } else {
            if (r.pred === "OK") tn++;
            else if (r.pred === "NG") fp++;
            else revOk++;
          }
        }
        const totalOk = valOkFiles.length;
        const totalNg = valNgFiles.length;
        const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
        const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
        const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
        const fpr = totalOk > 0 ? fp / totalOk : 0;
        // Honest mAP@0.5: requires box-level Ground Truth; never fabricate mAP from image-level labels!
        const map50 = "N/A (Image-Level · ต้องมี Box GT สำหรับ YOLO mAP)";

        // Save validation metrics onto latest CANDIDATE or ACTIVE model version for this product
        const latestVer = (window._cachedModelVersions || []).find((m) => m.product_id === pid);
        if (latestVer) {
          const metricsObj = { total_ok: totalOk, total_ng: totalNg, tp, tn, fp, fn, precision: Number(precision.toFixed(4)), recall: Number(recall.toFixed(4)), f1: Number(f1.toFixed(4)), fpr: Number(fpr.toFixed(4)), map_50: "N/A" };
          try {
            if (usePythonBackend) {
              await QCApp.apiFetch(`/api/models/versions/${encodeURIComponent(latestVer.model_id)}/metrics`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ metrics: metricsObj }),
              });
            } else {
              await QCApp.cloudSaveValidationMetrics(latestVer.model_id, metricsObj);
            }
            await loadModelVersions();
          } catch {
            // non-fatal
          }
        }

        document.getElementById("val-model-version-badge").textContent = `${pid} · ${latestVer ? latestVer.version : (usePythonBackend ? "Python Anomalib" : QCBrowserVision.MODEL_VERSION)}`;
        document.getElementById("val-results-wrap").classList.remove("hidden");
        document.getElementById("val-metrics-grid").innerHTML = `
          <div class="kv-item"><div class="kv-k">OK / NG Samples</div><div class="kv-v tabular">OK: ${totalOk} · NG: ${totalNg}</div></div>
          <div class="kv-item"><div class="kv-k">False Positive Rate (FPR)</div><div class="kv-v tabular" style="color:${fpr <= 0.1 ? "var(--ok-text)" : "var(--ng-text)"};">${(fpr * 100).toFixed(1)}%</div></div>
          <div class="kv-item"><div class="kv-k">Precision</div><div class="kv-v tabular">${(precision * 100).toFixed(1)}%</div></div>
          <div class="kv-item"><div class="kv-k">Recall</div><div class="kv-v tabular">${(recall * 100).toFixed(1)}%</div></div>
          <div class="kv-item"><div class="kv-k">F1 Score</div><div class="kv-v tabular">${(f1 * 100).toFixed(1)}%</div></div>
          <div class="kv-item"><div class="kv-k">mAP@0.5 / REVIEW</div><div class="kv-v tabular" style="font-size:12px;">${map50} · REV ${revOk}/${revNg}</div></div>
        `;
        document.getElementById("val-confusion-matrix").innerHTML = `
          <div class="kv-item" style="border-color:var(--ok-border);background:var(--ok-soft);"><div class="kv-k">True Negative (OK → OK)</div><div class="kv-v tabular" style="font-size:20px;color:var(--ok-text);">${tn}</div></div>
          <div class="kv-item" style="border-color:var(--ng-border);background:var(--ng-soft);"><div class="kv-k">False Positive (OK → NG)</div><div class="kv-v tabular" style="font-size:20px;color:var(--ng-text);">${fp}</div></div>
          <div class="kv-item" style="border-color:var(--review-border);background:var(--review-soft);"><div class="kv-k">False Negative (NG → OK)</div><div class="kv-v tabular" style="font-size:20px;color:var(--review-text);">${fn}</div></div>
          <div class="kv-item" style="border-color:var(--ok-border);background:var(--ok-soft);"><div class="kv-k">True Positive (NG → NG)</div><div class="kv-v tabular" style="font-size:20px;color:var(--ok-text);">${tp}</div></div>
        `;
        document.getElementById("val-per-image-list").innerHTML = rows
          .map((r) => `
            <div class="list-row">
              <span class="badge ${QCApp.badgeClass(r.pred)}">${QCApp.escapeHtml(r.pred)}</span>
              <div class="list-meta">
                <div class="list-title">${QCApp.escapeHtml(r.name)} (จริง: ${r.gt})</div>
                <div class="list-sub">Raw=${r.score != null ? Number(r.score).toFixed(3) : "-"} / Th=${r.threshold != null ? Number(r.threshold).toFixed(3) : "-"} · AI Judge: ${QCApp.escapeHtml(r.aiJudge)} · ${QCApp.escapeHtml(r.reason.slice(0, 110))}</div>
              </div>
            </div>`)
          .join("");
        QCApp.showToast(`Validation เสร็จสิ้น (${rows.length} ภาพ · FPR ${(fpr * 100).toFixed(1)}%)`, "success");
      } catch (err) {
        QCApp.showToast(`Validation Error: ${err.message}`, "error", 5000);
      } finally {
        runBtn.disabled = false;
        runBtn.innerHTML = origHtml;
        if (window.lucide) window.lucide.createIcons();
      }
    });
  }

  // ------------------------------------------------------------------
  // AI VISION JUDGE (SERVER ENV), BACKEND & SUPABASE CONNECTION
  // ------------------------------------------------------------------
  async function refreshAIVisionBadge() {
    const badge = document.getElementById("ai-vision-status-badge");
    const detail = document.getElementById("ai-server-env-detail");
    if (!badge) return;
    const st = await QCApp.getAIVisionStatus(true);
    if (st.server_key_configured) {
      badge.textContent = `Active (${st.groq_configured ? "Groq Vision" : "Gemini Vision"})`;
      badge.className = "badge badge-ok";
      if (detail) {
        detail.className = "alert alert-success";
        detail.innerHTML = `<i data-lucide="shield-check"></i><div><strong>AI Vision Judge พร้อมใช้งาน (Server Environment):</strong> โมเดล <code>${QCApp.escapeHtml(st.model)}</code> — ส่งภาพจริง + Reference Images ไปวิเคราะห์ร่วมกับ PatchCore/YOLO/OpenCV อัตโนมัติ</div>`;
      }
    } else {
      badge.textContent = "Server ENV Not Configured";
      badge.className = "badge badge-review";
      if (detail) {
        detail.className = "alert alert-warning";
        detail.innerHTML = `<i data-lucide="alert-triangle"></i><div>ยังไม่ได้ตั้งค่า <code>GROQ_API_KEY</code> หรือ <code>GEMINI_API_KEY</code> ใน Vercel Environment Variables / เซิร์ฟเวอร์ Python — ระบบจะทำงานด้วย PatchCore + OpenCV และแสดง AI Vision Judge เป็น NOT_AVAILABLE</div>`;
      }
    }
    if (window.lucide) window.lucide.createIcons();
  }

  function bindConnectionForm() {
    const sb = QCApp.getSupabaseConfig();
    document.getElementById("conn-backend-url").value = QCApp.getBackendUrl();
    document.getElementById("conn-sb-url").value = sb.url;
    document.getElementById("conn-sb-key").value = sb.key;

    document.getElementById("btn-save-conn").addEventListener("click", async () => {
      const bUrl = document.getElementById("conn-backend-url").value.trim();
      const sUrl = document.getElementById("conn-sb-url").value.trim();
      const sKey = document.getElementById("conn-sb-key").value.trim();
      QCApp.setBackendUrl(bUrl);
      QCApp.setSupabaseConfig(sUrl, sKey);
      usePythonBackend = Boolean(bUrl);
      QCApp.showToast("บันทึกการตั้งค่าการเชื่อมต่อแล้ว", "success");
      QCLayout.refreshStatusPills();
    });

    document.getElementById("btn-test-backend").addEventListener("click", async () => {
      const box = document.getElementById("conn-test-result");
      box.classList.remove("hidden");
      if (!QCApp.hasPythonBackend()) {
        box.className = "alert alert-info";
        box.textContent = "กำลังใช้งานโหมด Supabase Cloud (ไม่ต้องต่อ Python Backend ก็เทรน 10 ภาพและตรวจชิ้นงานได้ทันที)";
        return;
      }
      try {
        const st = await QCApp.apiFetch("/api/system/status?check_supabase=true");
        box.className = "alert alert-success";
        box.textContent = `Python Backend Online (${st.backend}, OpenCV ${st.opencv_version}) · Model Ready: ${st.model_ready ? "YES" : "NO"}`;
      } catch (err) {
        box.className = "alert alert-warning";
        box.textContent = `เชื่อมต่อ Python Backend ไม่ได้ (${err.message}) — ระบบจะใช้โหมด Supabase Cloud แทนอัตโนมัติ`;
      }
    });

    document.getElementById("btn-test-supabase").addEventListener("click", async () => {
      const box = document.getElementById("conn-test-result");
      box.classList.remove("hidden");
      try {
        await QCApp.supabaseRequest("inspection_records", "?select=inspection_code,detections&limit=1");
        await QCApp.supabaseRequest("training_samples", "?select=id,image_data_url,annotations&limit=1");
        box.className = "alert alert-success";
        box.textContent = "เชื่อมต่อ Supabase สำเร็จ! ตารางและคอลัมน์ทั้งหมดพร้อมใช้งาน 100%";
      } catch (err) {
        box.className = "alert alert-warning";
        box.textContent = `Supabase เชื่อมต่อได้แล้ว แต่ยังขาดคอลัมน์บางส่วน (${err.message}) — กรุณารันไฟล์ supabase/schema.sql ใน Supabase SQL Editor 1 ครั้ง`;
      }
    });
  }
})();
