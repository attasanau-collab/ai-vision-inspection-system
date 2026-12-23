/**
 * Dashboard Controller (index.html)
 * Works seamlessly in BOTH Python FastAPI mode and Standalone Vercel + Supabase Cloud mode.
 */

(() => {
  let passRateChart = null;
  let trendChart = null;
  let defectChart = null;

  document.addEventListener("DOMContentLoaded", async () => {
    QCLayout.mount("home");
    await loadDashboard();
  });

  async function loadDashboard() {
    const sourceBadge = document.getElementById("data-source-badge");
    const alertEl = document.getElementById("model-alert");

    if (QCApp.hasPythonBackend()) {
      try {
        const [stats, status] = await Promise.all([
          QCApp.apiFetch("/api/dashboard/stats"),
          QCApp.apiFetch("/api/system/status"),
        ]);
        if (sourceBadge) {
          sourceBadge.textContent = "Python + Supabase";
          sourceBadge.className = "badge badge-ok";
        }
        if (!status.model_ready && alertEl) alertEl.classList.remove("hidden");
        renderDashboard(stats);
        return;
      } catch {
        // fall back seamlessly to Supabase Cloud
      }
    }

    // Standalone Supabase Cloud Mode (Free MobileNet v2 PatchCore)
    const [rows, model] = await Promise.all([
      QCApp.cloudListInspections(),
      QCApp.cloudGetBrowserModel(),
    ]);
    const ready = Boolean(model && (model.version === "patchcore-v4" || model.version === "patchcore-v3") && model.ok_tile_banks?.length);

    if (sourceBadge) {
      sourceBadge.textContent = ready ? "PatchCore AI + Supabase" : "Supabase Cloud";
      sourceBadge.className = ready ? "badge badge-ok" : "badge badge-blue";
    }
    if (!ready && alertEl) {
      alertEl.classList.remove("hidden");
      document.getElementById("model-alert-title").textContent = "เทรน AI อัตโนมัติ (ฟรี 100% · ไม่ต้องลากกรอบเอง)";
      document.getElementById("model-alert-desc").textContent =
        "ไปที่หน้า Settings -> เพิ่มรูปสินค้าปกติ (OK) 3–10 รูป แล้วกด 'ให้ AI เรียนรู้เองอัตโนมัติ' ระบบจะแยกเฉพาะตัวสินค้า (ตัดพื้นหลังออกเอง) และตรวจจับจุดเสียให้ทันที";
    }
    renderDashboard(computeStats(rows || []));
  }

  function computeStats(rows) {
    const total = rows.length;
    const ok_count = rows.filter((r) => r.decision === "OK").length;
    const ng_count = rows.filter((r) => r.decision === "NG").length;
    const review_count = rows.filter((r) => r.decision === "REVIEW").length;
    const pass_rate = total > 0 ? Math.round((ok_count / total) * 10000) / 100 : 0;

    const dailyMap = {};
    const defectMap = {};
    for (const r of rows) {
      const day = String(r.created_at || "").slice(0, 10);
      if (day) {
        if (!dailyMap[day]) dailyMap[day] = { day, ok_count: 0, ng_count: 0, review_count: 0 };
        if (r.decision === "OK") dailyMap[day].ok_count++;
        else if (r.decision === "NG") dailyMap[day].ng_count++;
        else dailyMap[day].review_count++;
      }
      if (Array.isArray(r.detections)) {
        for (const d of r.detections) {
          if (d.status_tag !== "OK" && d.class_name) {
            defectMap[d.class_name] = (defectMap[d.class_name] || 0) + 1;
          }
        }
      }
    }

    const daily_trend = Object.values(dailyMap)
      .sort((a, b) => a.day.localeCompare(b.day))
      .slice(-7);
    const defect_distribution = Object.entries(defectMap)
      .map(([class_name, cnt]) => ({ class_name, cnt }))
      .sort((a, b) => b.cnt - a.cnt)
      .slice(0, 8);

    const recent_inspections = rows.slice(0, 6).map((r) => ({
      id: r.id || r.inspection_code,
      inspection_code: r.inspection_code || String(r.id),
      product_id: r.product_id || "Unassigned",
      product_name: r.product_name || "-",
      decision: r.decision || "REVIEW",
      defect_count: r.defect_count || 0,
      avg_confidence: r.avg_confidence || 0,
      annotated_image_url: r.annotated_image_url || "",
      created_at: r.created_at,
    }));

    return { total, ok_count, ng_count, review_count, pass_rate, daily_trend, defect_distribution, recent_inspections };
  }

  function renderDashboard(stats) {
    document.getElementById("kpi-total").textContent = stats.total;
    document.getElementById("kpi-ok").textContent = stats.ok_count;
    document.getElementById("kpi-ng").textContent = stats.ng_count;
    document.getElementById("kpi-review").textContent = stats.review_count;

    document.getElementById("ring-ok-count").textContent = stats.ok_count;
    document.getElementById("ring-ng-count").textContent = stats.ng_count;
    document.getElementById("ring-review-count").textContent = stats.review_count;
    document.getElementById("ring-total-count").textContent = `${stats.total} ชิ้น`;
    document.getElementById("pass-rate-text").textContent = `${Number(stats.pass_rate || 0).toFixed(1)}%`;

    renderPassRateRing(stats);
    renderTrendChart(stats.daily_trend || []);
    renderDefectChart(stats.defect_distribution || []);
    renderRecentList(stats.recent_inspections || []);
  }

  function renderPassRateRing(stats) {
    const ctx = document.getElementById("passRateChart");
    if (!ctx || !window.Chart) return;
    if (passRateChart) passRateChart.destroy();
    const hasData = stats.total > 0;
    passRateChart = new Chart(ctx, {
      type: "doughnut",
      data: {
        labels: ["OK", "NG", "REVIEW"],
        datasets: [
          {
            data: hasData ? [stats.ok_count, stats.ng_count, stats.review_count] : [1],
            backgroundColor: hasData ? ["#16a34a", "#dc2626", "#d97706"] : ["#e5e9ef"],
            borderWidth: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: true,
        cutout: "74%",
        plugins: { legend: { display: false }, tooltip: { enabled: hasData } },
      },
    });
  }

  function renderTrendChart(days) {
    const ctx = document.getElementById("trendChart");
    if (!ctx || !window.Chart) return;
    if (trendChart) trendChart.destroy();
    const labels = days.length ? days.map((d) => d.day.slice(5)) : ["No Data"];
    trendChart = new Chart(ctx, {
      type: "bar",
      data: {
        labels,
        datasets: [
          { label: "OK", data: days.length ? days.map((d) => d.ok_count) : [0], backgroundColor: "#16a34a", borderRadius: 4 },
          { label: "NG", data: days.length ? days.map((d) => d.ng_count) : [0], backgroundColor: "#dc2626", borderRadius: 4 },
          { label: "REVIEW", data: days.length ? days.map((d) => d.review_count) : [0], backgroundColor: "#d97706", borderRadius: 4 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { stacked: true, grid: { display: false } },
          y: { stacked: true, beginAtZero: true, ticks: { precision: 0 } },
        },
        plugins: { legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 12 } } } },
      },
    });
  }

  function renderDefectChart(dist) {
    const ctx = document.getElementById("defectChart");
    if (!ctx || !window.Chart) return;
    if (defectChart) defectChart.destroy();
    defectChart = new Chart(ctx, {
      type: "bar",
      data: {
        labels: dist.length ? dist.map((d) => d.class_name) : ["No defects recorded"],
        datasets: [{ label: "Count", data: dist.length ? dist.map((d) => d.cnt) : [0], backgroundColor: "#2563eb", borderRadius: 5 }],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        scales: { x: { beginAtZero: true, ticks: { precision: 0 } }, y: { grid: { display: false } } },
        plugins: { legend: { display: false } },
      },
    });
  }

  function renderRecentList(items) {
    const container = document.getElementById("recent-list");
    if (!items.length) {
      container.innerHTML = `<div style="text-align:center;padding:28px 12px;color:var(--text-muted);">ยังไม่มีรายการตรวจสอบในระบบ — กดปุ่ม <strong>Inspect</strong> เพื่อเริ่มตรวจสอบชิ้นงานแรก</div>`;
      return;
    }

    container.innerHTML = items
      .map((item) => {
        const thumb = item.annotated_image_url
          ? `<img class="list-thumb" src="${QCApp.escapeHtml(QCApp.mediaUrl(item.annotated_image_url))}" alt="Part" />`
          : `<div class="list-thumb" style="display:flex;align-items:center;justify-content:center;color:var(--text-muted);font-size:11px;">IMG</div>`;
        return `
          <a class="list-row" href="result.html?id=${encodeURIComponent(item.id)}">
            ${thumb}
            <div class="list-meta">
              <div class="list-title">${QCApp.escapeHtml(item.product_id)} · ${QCApp.escapeHtml(item.product_name)}</div>
              <div class="list-sub">${QCApp.escapeHtml(item.inspection_code)} · ตำหนิ ${item.defect_count} จุด · ${QCApp.formatDateTime(item.created_at)}</div>
            </div>
            <span class="badge ${QCApp.badgeClass(item.decision)}">${QCApp.escapeHtml(item.decision)}</span>
          </a>`;
      })
      .join("");
  }
})();
