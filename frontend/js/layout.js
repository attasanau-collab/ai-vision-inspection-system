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

    // Clean sticky Top Bar (shows on both mobile & desktop with minimal hairline status chip)
    const appShell = document.querySelector(".app-shell");
    if (appShell && !document.getElementById("mobile-brand-bar")) {
      const bar = document.createElement("div");
      bar.id = "mobile-brand-bar";
      bar.className = "mobile-brand-bar";
      const leftHtml =
        activeKey === "result"
          ? `
        <div class="mobile-brand-left">
          <a href="history.html" class="mobile-back-btn">
            <i data-lucide="chevron-left"></i>
            <span>History</span>
          </a>
          <div style="border-left:1px solid var(--border);padding-left:10px;">
            <div class="mobile-brand-title">${meta.title}</div>
          </div>
        </div>`
          : `
        <div class="mobile-brand-left">
          <div class="mobile-brand-icon">
            <i data-lucide="${meta.icon}"></i>
          </div>
          <div style="min-width:0;">
            <div class="mobile-brand-title">${meta.title}</div>
            <div class="mobile-brand-sub">${meta.sub}</div>
          </div>
        </div>`;

      bar.innerHTML = `
        ${leftHtml}
        <span id="mobile-brand-pill" class="topbar-status-chip is-warn">
          <span class="status-dot warn"></span>
          <span>Loading</span>
        </span>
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
          <span class="nav-icon-pill"><i data-lucide="${n.icon}"></i></span>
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
    const syncPills = (isReady, text) => {
      const dotCls = isReady ? "online" : "warn";
      const html = `<span class="status-dot ${dotCls}"></span><span>${text}</span>`;
      if (headerPill) {
        headerPill.className = `topbar-status-chip ${isReady ? "is-ready" : "is-warn"}`;
        headerPill.innerHTML = html;
      }
      if (mobilePill) {
        mobilePill.className = `topbar-status-chip ${isReady ? "is-ready" : "is-warn"}`;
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
            ? "PatchCore wide_resnet50_2"
            : st.yolo_ready
            ? `Model: ${st.active_model}`
            : "Model: Not Trained";
        }
        syncPills(Boolean(st.model_ready), st.patchcore_ready ? "PatchCore" : st.model_ready ? "Ready" : "Standby");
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
    if (bText) bText.textContent = groqReady ? "Groq AI Vision + Supabase" : "PatchCore + Supabase";
    if (mDot) mDot.className = ready ? "status-dot online" : "status-dot warn";
    if (mText) {
      mText.textContent = groqReady
        ? "Auto AI Vision"
        : localTrained
        ? `PatchCore (OK ${model.ok_count} / NG ${model.ng_count})`
        : "Standby · Ready to Train";
    }
    syncPills(ready, groqReady ? "AI Ready" : localTrained ? "Ready" : "Standby");
    return { mode: "supabase", model_ready: ready, model };
  }

  return { mount, refreshStatusPills };
})();
