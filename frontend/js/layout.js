/**
 * Shared Navigation Shell (Mobile Bottom Nav + Desktop Sidebar) + Live System Status Pill.
 * Supports both Python FastAPI Backend mode and Standalone Vercel + Supabase Cloud mode.
 */

window.QCLayout = (() => {
  const NAV_ITEMS = [
    { key: "home", label: "Home", labelTh: "หน้าหลัก", href: "index.html", icon: "layout-dashboard" },
    { key: "inspect", label: "Inspect", labelTh: "ตรวจสอบ", href: "inspection.html", icon: "camera" },
    { key: "history", label: "History", labelTh: "ประวัติ", href: "history.html", icon: "history" },
    { key: "settings", label: "Settings", labelTh: "ตั้งค่า", href: "settings.html", icon: "settings" },
  ];

  function mount(activeKey) {
    const sidebar = document.getElementById("desktop-sidebar");
    if (sidebar) {
      sidebar.innerHTML = `
        <div class="sidebar-brand">
          <div class="sidebar-brand-icon">
            <i data-lucide="clipboard-check"></i>
          </div>
          <div>
            <div class="sidebar-brand-title">QC Inspection</div>
            <div class="sidebar-brand-sub">YOLO · OpenCV · Supabase</div>
          </div>
        </div>
        <nav class="sidebar-nav">
          ${NAV_ITEMS.map(
            (n) => `
            <a href="${n.href}" class="${n.key === activeKey ? "active" : ""}">
              <i data-lucide="${n.icon}"></i>
              <span>${n.label} <small style="opacity:0.65;font-weight:400;">· ${n.labelTh}</small></span>
            </a>`
          ).join("")}
        </nav>
        <div class="sidebar-footer" id="sidebar-status-box">
          <div style="display:flex;align-items:center;gap:7px;">
            <span class="status-dot warn" id="sb-backend-dot"></span>
            <span id="sb-backend-text">Checking engine...</span>
          </div>
          <div style="display:flex;align-items:center;gap:7px;">
            <span class="status-dot warn" id="sb-model-dot"></span>
            <span id="sb-model-text">Checking model...</span>
          </div>
        </div>
      `;
    }

    const bottomNav = document.getElementById("mobile-bottom-nav");
    if (bottomNav) {
      bottomNav.innerHTML = NAV_ITEMS.map(
        (n) => `
        <a href="${n.href}" class="${n.key === activeKey ? "active" : ""}">
          <i data-lucide="${n.icon}"></i>
          <span>${n.label}</span>
        </a>`
      ).join("");
    }

    if (window.lucide) {
      window.lucide.createIcons();
    }

    refreshStatusPills();
  }

  async function refreshStatusPills() {
    const bDot = document.getElementById("sb-backend-dot");
    const bText = document.getElementById("sb-backend-text");
    const mDot = document.getElementById("sb-model-dot");
    const mText = document.getElementById("sb-model-text");
    const headerPill = document.getElementById("header-status-pill");

    if (QCApp.hasPythonBackend()) {
      try {
        const st = await QCApp.apiFetch("/api/system/status");
        if (bDot) bDot.className = "status-dot online";
        if (bText) bText.textContent = "Python YOLO + Supabase";
        if (mDot) mDot.className = st.model_ready ? "status-dot online" : "status-dot warn";
        if (mText) {
          mText.textContent = st.model_ready
            ? st.yolo_ready
              ? `Model: ${st.active_model}`
              : `Model: 10-Img Ref (${st.reference_sample_count})`
            : "Model: Not Trained";
        }
        if (headerPill) {
          headerPill.className = `badge ${st.model_ready ? "badge-ok" : "badge-review"}`;
          headerPill.innerHTML = `<span class="status-dot ${st.model_ready ? "online" : "warn"}"></span>${
            st.model_ready ? "Model Ready" : "Model Not Ready"
          }`;
        }
        return { mode: "python", ...st };
      } catch {
        // fall through to Supabase Cloud mode
      }
    }

    // Standalone Vercel + Supabase Cloud Mode
    const [model, aiStatus] = await Promise.all([
      QCApp.cloudGetBrowserModel(),
      QCApp.getAIVisionStatus(),
    ]);
    const localTrained = Boolean(model && (model.ok_templates?.length || model.defect_prototypes?.length));
    const ready = Boolean(aiStatus.ready || localTrained);

    if (bDot) bDot.className = "status-dot online";
    if (bText) bText.textContent = aiStatus.ready ? "AI Vision + Supabase" : "Supabase Cloud Mode";
    if (mDot) mDot.className = ready ? "status-dot online" : "status-dot warn";
    if (mText) {
      mText.textContent = aiStatus.ready
        ? `Auto AI Vision${localTrained ? ` + ${model.sample_count} Refs` : ""}`
        : localTrained
        ? `Cloud Model (${model.sample_count} imgs)`
        : "Setup AI Key / Train 10";
    }
    if (headerPill) {
      headerPill.className = `badge ${ready ? "badge-ok" : "badge-review"}`;
      headerPill.innerHTML = `<span class="status-dot ${ready ? "online" : "warn"}"></span>${
        aiStatus.ready ? "AI Vision Ready" : localTrained ? "Model Ready" : "Setup AI / Train"
      }`;
    }
    return { mode: "supabase", model_ready: ready, ai_ready: aiStatus.ready, model };
  }

  return { mount, refreshStatusPills };
})();
