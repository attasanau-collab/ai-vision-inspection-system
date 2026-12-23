/**
 * Inspection Page Controller (inspection.html)
 * - Real Web MediaDevices API with rear camera (facingMode: environment)
 * - iOS Safari & Android Chrome compatible (playsinline, muted, HTTPS detection + Gallery/Native camera fallback)
 * - Multi-angle image attachments
 * - Runs full 5-step FastAPI YOLO + OpenCV + 10-Point Verification pipeline
 */

(() => {
  let mediaStream = null;
  let capturedFile = null;
  let extraFiles = [];
  let savedProducts = [];

  document.addEventListener("DOMContentLoaded", async () => {
    QCLayout.mount("inspect");
    bindEvents();
    await loadInitialState();
  });

  async function loadInitialState() {
    try {
      const [status, prodRes] = await Promise.all([
        QCApp.apiFetch("/api/system/status"),
        QCApp.apiFetch("/api/products"),
      ]);
      if (!status.model_ready) {
        document.getElementById("inspect-model-warning").classList.remove("hidden");
      }
      savedProducts = prodRes.items || [];
      populateProducts(savedProducts);
    } catch {
      document.getElementById("inspect-model-warning").classList.remove("hidden");
    }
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
        document.getElementById("toggle-defect-only").checked = Boolean(found.defect_only_mode);
      }
    });

    document.getElementById("btn-run-inspection").addEventListener("click", runInspection);

    document.getElementById("tab-show-annotated").addEventListener("click", () => {
      document.getElementById("tab-show-annotated").classList.add("active");
      document.getElementById("tab-show-original").classList.remove("active");
      document.getElementById("result-annotated-img").classList.remove("hidden");
      document.getElementById("result-original-img").classList.add("hidden");
    });

    document.getElementById("tab-show-original").addEventListener("click", () => {
      document.getElementById("tab-show-original").classList.add("active");
      document.getElementById("tab-show-annotated").classList.remove("active");
      document.getElementById("result-original-img").classList.remove("hidden");
      document.getElementById("result-annotated-img").classList.add("hidden");
    });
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
      const isSecure = window.isSecureContext;
      showCameraError(
        isSecure
          ? "เบราว์เซอร์นี้ไม่รองรับ Web Camera API — กรุณากดปุ่ม 'กล้องมือถือ (Native)' หรือ 'เลือกจาก Gallery' แทน"
          : "เบราว์เซอร์มือถือบังคับให้ใช้ HTTPS หรือ localhost สำหรับเปิดกล้องสด — กรุณาเปิดผ่าน Vercel (HTTPS) หรือกดปุ่ม 'กล้องมือถือ (Native)' / 'เลือกจาก Gallery' แทน"
      );
      return;
    }

    try {
      const constraints = {
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280 },
          height: { ideal: 960 },
        },
        audio: false,
      };
      mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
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
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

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
    btn.innerHTML = `<span class="spinner"></span><span>กำลังประมวลผล YOLO + OpenCV...</span>`;

    try {
      const fd = new FormData();
      fd.append("file", capturedFile);
      for (const ef of extraFiles) {
        fd.append("extra_files", ef);
      }
      fd.append("product_id", document.getElementById("input-product-id").value.trim());
      fd.append("part_number", document.getElementById("input-part-number").value.trim());
      fd.append("product_name", document.getElementById("input-product-name").value.trim());
      fd.append("material", document.getElementById("input-material").value.trim());
      fd.append("work_order", document.getElementById("input-work-order").value.trim());
      fd.append("defect_only_mode", document.getElementById("toggle-defect-only").checked ? "true" : "false");

      const result = await QCApp.apiFetch("/api/inspection/run", {
        method: "POST",
        body: fd,
      });

      renderInlineResult(result);
      QCApp.showToast(`ตรวจสอบเสร็จสิ้น: ${result.decision}`, result.decision === "OK" ? "success" : result.decision === "NG" ? "error" : "warning");
    } catch (err) {
      QCApp.showToast(err.message || "เกิดข้อผิดพลาดในการตรวจสอบ", "error", 5000);
    } finally {
      btn.disabled = false;
      btn.innerHTML = origHtml;
      if (window.lucide) window.lucide.createIcons();
    }
  }

  function renderInlineResult(res) {
    const sec = document.getElementById("inline-result-section");
    sec.classList.remove("hidden");

    const banner = document.getElementById("inline-verdict-banner");
    banner.className = `verdict-banner ${res.decision}`;
    document.getElementById("inline-decision").textContent = res.decision;
    document.getElementById("inline-reason").textContent = res.decision_reason || "";
    document.getElementById("inline-defect-count").textContent = res.defect_count;

    document.getElementById("btn-view-full-report").href = `result.html?id=${encodeURIComponent(res.id)}`;

    const annImg = document.getElementById("result-annotated-img");
    const origImg = document.getElementById("result-original-img");
    annImg.src = QCApp.mediaUrl(res.annotated_image_url);
    origImg.src = QCApp.mediaUrl(res.original_image_url);
    annImg.classList.remove("hidden");
    origImg.classList.add("hidden");
    document.getElementById("tab-show-annotated").classList.add("active");
    document.getElementById("tab-show-original").classList.remove("active");

    document.getElementById("inline-confidence").textContent =
      res.avg_confidence > 0 ? `${(res.avg_confidence * 100).toFixed(1)}%` : "N/A";
    document.getElementById("inline-ok-nok").textContent = `OK: ${res.ok_region_count} · NOK: ${res.defect_count}`;
    document.getElementById("inline-cv-regions").textContent = `${
      (res.opencv_analysis && res.opencv_analysis.abnormal_region_count) || 0
    } บริเวณ`;
    document.getElementById("inline-time").textContent = `${res.processing_time_ms || 0} ms`;

    const list = document.getElementById("inline-defects-list");
    if (!res.detections || !res.detections.length) {
      list.innerHTML = `
        <div class="alert alert-info">
          <i data-lucide="info"></i>
          <div>${
            res.model_ready
              ? "ไม่พบ Bounding Box ในภาพนี้"
              : "ยังไม่ได้เทรนโมเดลตรวจจับตำหนิ — กรุณาเทรน 10 ภาพในหน้า Settings เพื่อแสดงกรอบสีเขียว (OK) และกรอบสีแดง (NOK)"
          }</div>
        </div>`;
    } else {
      list.innerHTML = res.detections
        .map((d) => {
          const isOk = d.status_tag === "OK";
          return `
            <div class="list-row">
              <span class="badge ${isOk ? "badge-ok" : "badge-ng"}">${isOk ? "OK" : "NOK"}</span>
              <div class="list-meta">
                <div class="list-title">${QCApp.escapeHtml(d.class_name)}</div>
                <div class="list-sub">Confidence: ${(d.confidence * 100).toFixed(1)}% · Source: ${QCApp.escapeHtml(d.source)} · Area: ${d.area_px} px²</div>
              </div>
            </div>`;
        })
        .join("");
    }

    if (window.lucide) window.lucide.createIcons();
    sec.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  window.addEventListener("beforeunload", stopCameraStream);
})();
