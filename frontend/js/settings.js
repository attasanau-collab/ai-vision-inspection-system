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
    await Promise.all([loadTrainingSamples(), loadTrainingStatus(), loadProducts(), loadSettings(), refreshAIVisionBadge()]);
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
    ["train", "products", "vision", "connection"].forEach((t) => {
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
        let added = 0;
        for (const f of files) {
          try {
            if (usePythonBackend) {
              const fd = new FormData();
              fd.append("file", f);
              fd.append("product_id", "GENERAL");
              fd.append("sample_type", sampleType);
              fd.append("annotations_json", "[]");
              await QCApp.apiFetch("/api/training/samples", { method: "POST", body: fd });
            } else {
              const compressed = await QCBrowserVision.compressImage(f, 640, 0.78);
              await QCApp.cloudAddTrainingSample({
                product_id: "GENERAL",
                sample_type: sampleType,
                image_name: f.name || `${sampleType}_${Date.now()}.jpg`,
                image_data_url: compressed.dataUrl,
                image_width: compressed.width,
                image_height: compressed.height,
                annotations: [],
                notes: sampleType === "OK" ? "Good Reference" : "Defect Sample",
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
    if (!currentFile) {
      QCApp.showToast("กรุณาเลือกหรือถ่ายภาพก่อนบันทึก", "warning");
      return;
    }
    const sampleType = document.getElementById("train-sample-type").value;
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
        fd.append("product_id", "GENERAL");
        fd.append("sample_type", sampleType);
        fd.append("annotations_json", JSON.stringify(boxes));
        await QCApp.apiFetch("/api/training/samples", { method: "POST", body: fd });
        QCApp.showToast("บันทึกภาพตัวอย่างเข้าชุดเทรนแล้ว", "success");
      } else {
        const compressed = await QCBrowserVision.compressImage(currentFile, 640, 0.78);
        const { synced } = await QCApp.cloudAddTrainingSample({
          product_id: "GENERAL",
          sample_type: sampleType,
          image_name: currentFile.name || `sample_${Date.now()}.jpg`,
          image_data_url: compressed.dataUrl,
          image_width: compressed.width,
          image_height: compressed.height,
          annotations: boxes,
          notes: "",
        });
        QCApp.showToast(
          synced ? "บันทึกภาพตัวอย่างลง Supabase สำเร็จ" : "บันทึกภาพตัวอย่างแล้ว (อัปเดต supabase/schema.sql เพื่อซิงก์คลาวด์)",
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
      let items = [];
      if (usePythonBackend) {
        const data = await QCApp.apiFetch("/api/training/samples");
        items = data.items || [];
      } else {
        items = await QCApp.cloudListTrainingSamples();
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
          return `
            <div class="list-row">
              ${thumbHtml}
              <div class="list-meta">
                <div class="list-title">Sample #${s.id} · ${QCApp.escapeHtml(s.sample_type)}</div>
                <div class="list-sub">กรอบ OK: ${okN} · กรอบ NOK: ${ngN} · ${s.image_width || 0}×${s.image_height || 0}</div>
              </div>
              <button type="button" class="btn btn-danger-outline btn-sm" onclick="window._deleteSample('${s.id}')">ลบ</button>
            </div>`;
        })
        .join("");
    } catch {
      wrap.innerHTML = `<div class="form-hint">ไม่สามารถโหลดชุดภาพเทรนได้</div>`;
    }
  }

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

    if (usePythonBackend) {
      try {
        const res = await QCApp.apiFetch("/api/training/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ product_id: "GENERAL", epochs, run_yolo: runYolo }),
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

    // Standalone Vercel + Supabase Cloud Auto-Training (MobileNet v2 PatchCore — FREE, ZERO box drawing!)
    const samples = await QCApp.cloudListTrainingSamples();
    const okSamples = samples.filter((s) => String(s.sample_type || "").toUpperCase() === "OK");
    if (okSamples.length < 2) {
      QCApp.showToast(`กรุณาเพิ่มรูปสินค้าปกติ (OK) อย่างน้อย 2 รูป (แนะนำ 5–10 รูป) เพื่อให้ AI เรียนรู้สินค้าที่สมบูรณ์`, "warning", 5000);
      return;
    }

    const btn = document.getElementById("btn-start-training");
    btn.disabled = true;
    try {
      updateTrainingUI({
        status: "running",
        progress: 10,
        stage: "Loading MobileNet v2 AI (Free On-Device)",
        message: `AI กำลังแยกวัตถุและเรียนรู้จากภาพจริง ${samples.length} ภาพอัตโนมัติ...`,
      });

      const model = await QCBrowserVision.trainFromSamples(samples, (pct, msg) => {
        updateTrainingUI({
          status: "running",
          progress: pct,
          stage: "AI Auto-Training (PatchCore)",
          message: msg,
        });
      });

      const { synced } = await QCApp.cloudSaveBrowserModel(model);
      updateTrainingUI({
        status: "completed",
        progress: 100,
        stage: "AI MobileNet v2 PatchCore Ready",
        message: `AI เรียนรู้สำเร็จจาก ${model.sample_count} ภาพ (OK ${model.ok_count} รูป / NG ${model.ng_count} รูป) · จับเฉพาะตัววัตถุตรงหน้าอัตโนมัติ${
          synced ? " · บันทึกขึ้น Supabase แล้ว" : ""
        }`,
      });
      QCApp.showToast("AI เรียนรู้สำเร็จ! ไปที่หน้า Inspect เพื่อถ่ายตรวจสินค้าได้เลย", "success", 4500);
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
      const payload = {
        product_id: document.getElementById("prod-id").value.trim(),
        part_number: document.getElementById("prod-part").value.trim(),
        product_name: document.getElementById("prod-name").value.trim(),
        material: document.getElementById("prod-material").value.trim(),
        work_order: document.getElementById("prod-wo").value.trim(),
        standard_width_mm: parseFloatOrNull(document.getElementById("prod-width").value),
        standard_height_mm: parseFloatOrNull(document.getElementById("prod-height").value),
        tolerance_mm: parseFloat(document.getElementById("prod-tol").value || "2.0"),
        pixels_per_mm: parseFloat(document.getElementById("prod-ppm").value || "0"),
        defect_only_mode: document.getElementById("prod-defect-only").checked,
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
    document.getElementById("prod-material").value = p.material || "";
    document.getElementById("prod-wo").value = p.work_order || "";
    document.getElementById("prod-width").value = p.standard_width_mm ?? "";
    document.getElementById("prod-height").value = p.standard_height_mm ?? "";
    document.getElementById("prod-tol").value = p.tolerance_mm ?? 2.0;
    document.getElementById("prod-ppm").value = p.pixels_per_mm ?? 0;
    document.getElementById("prod-defect-only").checked = Boolean(p.defect_only_mode ?? true);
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
  // AI VISION, BACKEND & SUPABASE CONNECTION
  // ------------------------------------------------------------------
  async function refreshAIVisionBadge() {
    const badge = document.getElementById("ai-vision-status-badge");
    if (!badge) return;
    const st = await QCApp.getAIVisionStatus(true);
    if (st.server_key_configured) {
      badge.textContent = "Ready (Vercel Server Key)";
      badge.className = "badge badge-ok";
    } else if (st.local_key_configured) {
      badge.textContent = "Ready (Device Key)";
      badge.className = "badge badge-ok";
    } else {
      badge.textContent = "Not Configured";
      badge.className = "badge badge-review";
    }
  }

  function bindConnectionForm() {
    const sb = QCApp.getSupabaseConfig();
    document.getElementById("conn-backend-url").value = QCApp.getBackendUrl();
    document.getElementById("conn-sb-url").value = sb.url;
    document.getElementById("conn-sb-key").value = sb.key;
    const groqInput = document.getElementById("conn-groq-key");
    if (groqInput) groqInput.value = QCApp.getGroqApiKey();
    const gInput = document.getElementById("conn-gemini-key");
    if (gInput) gInput.value = QCApp.getGeminiApiKey();

    const btnSaveAi = document.getElementById("btn-save-ai-key");
    if (btnSaveAi) {
      btnSaveAi.addEventListener("click", async () => {
        const groqKey = (document.getElementById("conn-groq-key")?.value || "").trim();
        const gemKey = (document.getElementById("conn-gemini-key")?.value || "").trim();
        if (!groqKey && !gemKey) {
          QCApp.showToast("กรุณาวาง Groq API Key (gsk_...) หรือ Gemini Key ก่อนบันทึก", "warning");
          return;
        }
        QCApp.setGroqApiKey(groqKey);
        QCApp.setGeminiApiKey(gemKey);
        await refreshAIVisionBadge();
        QCLayout.refreshStatusPills();
        QCApp.showToast("เปิดใช้งาน Auto AI Vision แล้ว! ถ่ายรูปตรวจสินค้าได้ทันทีโดยไม่ต้องเทรน", "success", 4500);
      });
    }

    const btnClearAi = document.getElementById("btn-clear-ai-key");
    if (btnClearAi) {
      btnClearAi.addEventListener("click", async () => {
        QCApp.setGroqApiKey("");
        QCApp.setGeminiApiKey("");
        if (document.getElementById("conn-groq-key")) document.getElementById("conn-groq-key").value = "";
        if (document.getElementById("conn-gemini-key")) document.getElementById("conn-gemini-key").value = "";
        await refreshAIVisionBadge();
        QCLayout.refreshStatusPills();
        QCApp.showToast("ล้าง AI Key ในเครื่องนี้แล้ว", "info");
      });
    }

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
