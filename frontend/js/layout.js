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

  const PAGE_META = {
    home: { title: "Dashboard", sub: "ภาพรวมการตรวจสอบคุณภาพ", icon: "layout-dashboard" },
    inspect: { title: "Inspection", sub: "ตรวจสอบคุณภาพชิ้นงาน", icon: "camera" },
    result: { title: "Inspection Result", sub: "รายละเอียดผลการตรวจสอบ", icon: "clipboard-check" },
    history: { title: "History", sub: "ประวัติการตรวจสอบทั้งหมด", icon: "history" },
    settings: { title: "Settings", sub: "ตั้งค่าระบบและเทรนโมเดล AI", icon: "settings" },
  };

  function mount(activeKey) {
    const navActiveKey = activeKey === "result" ? "history" : activeKey;
    const meta = PAGE_META[activeKey] || PAGE_META.home;

    // Clean sticky Mobile Top Bar showing the current page name, icon & live model pill
    const appShell = document.querySelector(".app-shell");
    if (appShell && !document.getElementById("mobile-brand-bar")) {
      const bar = document.createElement("div");
      bar.id = "mobile-brand-bar";
      bar.className = "mobile-brand-bar";
      bar.innerHTML = `
        <div class="mobile-brand-left">
          <div class="mobile-brand-icon">
            <i data-lucide="${meta.icon}"></i>
          </div>
          <div>
            <div class="mobile-brand-title">${meta.title}</div>
            <div class="mobile-brand-sub">${meta.sub}</div>
          </div>
        </div>
        <span id="mobile-brand-pill" class="badge badge-neutral">Checking...</span>
      `;
      appShell.insertBefore(bar, appShell.firstChild);
    }

    const sidebar = document.getElementById("desktop-sidebar");
    if (sidebar) {
      sidebar.innerHTML = `
        <div class="sidebar-brand">
          <div class="sidebar-brand-icon">
            <i data-lucide="clipboard-check"></i>
          </div>
          <div>
            <div class="sidebar-brand-title">QC Inspection</div>
            <div class="sidebar-brand-sub">Quality Control System</div>
          </div>
        </div>
        <nav class="sidebar-nav">
          ${NAV_ITEMS.map(
            (n) => `
            <a href="${n.href}" class="${n.key === navActiveKey ? "active" : ""}">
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
        <a href="${n.href}" class="${n.key === navActiveKey ? "active" : ""}">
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
    const mobilePill = document.getElementById("mobile-brand-pill");
    const syncPills = (cls, html) => {
      if (headerPill) {
        headerPill.className = cls;
        headerPill.innerHTML = html;
      }
      if (mobilePill) {
        mobilePill.className = cls;
        mobilePill.innerHTML = html;
      }
    };

    if (QCApp.hasPythonBackend()) {
      try {
        const st = await QCApp.apiFetch("/api/system/status");
        if (bDot) bDot.className = "status-dot online";
        if (bText) bText.textContent = "PatchCore (wide_resnet50_2)";
        if (mDot) mDot.className = st.model_ready ? "status-dot online" : "status-dot warn";
        if (mText) {
          mText.textContent = st.patchcore_ready
            ? `PatchCore wide_resnet50_2`
            : st.yolo_ready
            ? `Model: ${st.active_model}`
            : "Model: Not Trained";
        }
        syncPills(
          `badge ${st.model_ready ? "badge-ok" : "badge-review"}`,
          `<span class="status-dot ${st.model_ready ? "online" : "warn"}"></span>${
            st.patchcore_ready ? "PatchCore Ready" : st.model_ready ? "Model Ready" : "Train PatchCore"
          }`
        );
        return { mode: "python", ...st };
      } catch {
        // fall through to Supabase Cloud mode
      }
    }

    // Standalone Vercel + Supabase Cloud Mode (Free Groq AI Vision + MobileNet v2 PatchCore)
    const [model, aiStatus] = await Promise.all([
      QCApp.cloudGetBrowserModel(),
      QCApp.getAIVisionStatus(),
    ]);
    const localTrained = Boolean(model && model.version === "patchcore-v3" && model.ok_tile_banks?.length);
    const groqReady = Boolean(aiStatus.groq_configured || QCApp.getGroqApiKey());
    const ready = Boolean(groqReady || localTrained);

    if (bDot) bDot.className = "status-dot online";
    if (bText) bText.textContent = groqReady ? "Groq AI Vision + Supabase" : "MobileNet AI + Supabase";
    if (mDot) mDot.className = ready ? "status-dot online" : "status-dot warn";
    if (mText) {
      mText.textContent = groqReady
        ? "Auto AI Vision (No Train)"
        : localTrained
        ? `PatchCore AI (OK ${model.ok_count} / NG ${model.ng_count})`
        : "Auto-Train Ready";
    }
    syncPills(
      `badge ${ready ? "badge-ok" : "badge-review"}`,
      `<span class="status-dot ${ready ? "online" : "warn"}"></span>${
        groqReady ? "AI Vision Ready" : localTrained ? "AI Model Ready" : "Ready to Train"
      }`
    );
    return { mode: "supabase", model_ready: ready, model };
  }

  return { mount, refreshStatusPills };
})();
