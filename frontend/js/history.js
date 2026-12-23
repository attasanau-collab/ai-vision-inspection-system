/**
 * History Page Controller (history.html) — Dual-Mode (FastAPI or Supabase Cloud).
 */

(() => {
  let selectedDecision = "";

  document.addEventListener("DOMContentLoaded", async () => {
    QCLayout.mount("history");
    bindEvents();
    await loadHistory();
  });

  function bindEvents() {
    document.querySelectorAll("#decision-chips .chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedDecision = btn.dataset.val || "";
        document.querySelectorAll("#decision-chips .chip").forEach((b) => {
          b.className = "chip";
        });
        if (selectedDecision === "OK") btn.classList.add("active-ok");
        else if (selectedDecision === "NG") btn.classList.add("active-ng");
        else if (selectedDecision === "REVIEW") btn.classList.add("active-review");
        else btn.classList.add("active");
        loadHistory();
      });
    });

    document.getElementById("btn-apply-filters").addEventListener("click", loadHistory);
    document.getElementById("filter-search").addEventListener("keydown", (e) => {
      if (e.key === "Enter") loadHistory();
    });
    document.getElementById("btn-reset-filters").addEventListener("click", () => {
      selectedDecision = "";
      document.getElementById("filter-search").value = "";
      document.getElementById("filter-date-from").value = "";
      document.getElementById("filter-date-to").value = "";
      document.querySelectorAll("#decision-chips .chip").forEach((b, i) => {
        b.className = i === 0 ? "chip active" : "chip";
      });
      loadHistory();
    });
  }

  async function loadHistory() {
    const search = document.getElementById("filter-search").value.trim().toLowerCase();
    const dateFrom = document.getElementById("filter-date-from").value;
    const dateTo = document.getElementById("filter-date-to").value;

    if (QCApp.hasPythonBackend()) {
      try {
        const params = new URLSearchParams();
        if (selectedDecision) params.set("decision", selectedDecision);
        if (search) params.set("search", search);
        if (dateFrom) params.set("date_from", dateFrom);
        if (dateTo) params.set("date_to", dateTo);
        const data = await QCApp.apiFetch(`/api/inspection/history?${params.toString()}`);
        renderList(data.items || [], data.total || 0);
        return;
      } catch {
        // fall through to Supabase Cloud
      }
    }

    const rows = await QCApp.cloudListInspections();
    const filtered = rows
      .filter((r) => {
        if (selectedDecision && r.decision !== selectedDecision) return false;
        const dStr = String(r.created_at || "").slice(0, 10);
        if (dateFrom && dStr < dateFrom) return false;
        if (dateTo && dStr > dateTo) return false;
        if (search) {
          const hay = `${r.inspection_code || ""} ${r.product_id || ""} ${r.product_name || ""} ${r.part_number || ""}`.toLowerCase();
          if (!hay.includes(search)) return false;
        }
        return true;
      })
      .map((r) => ({
        id: r.id || r.inspection_code,
        inspection_code: r.inspection_code || String(r.id),
        product_id: r.product_id || "",
        product_name: r.product_name || "",
        decision: r.decision || "REVIEW",
        defect_count: r.defect_count || 0,
        defect_types: Array.isArray(r.detections)
          ? [...new Set(r.detections.filter((d) => d.status_tag !== "OK").map((d) => d.class_name))]
          : [],
        annotated_image_url: r.annotated_image_url || "",
        created_at: r.created_at,
      }));
    renderList(filtered, filtered.length);
  }

  function renderList(items, total) {
    const badgeEl = document.getElementById("history-count-badge");
    if (badgeEl) badgeEl.textContent = `${total} Records`;
    const list = document.getElementById("history-list");
    if (!items.length) {
      list.innerHTML = `<div class="form-hint" style="text-align:center;padding:30px 12px;">ไม่พบประวัติการตรวจสอบตามเงื่อนไขที่เลือก</div>`;
      return;
    }

    list.innerHTML = items
      .map((item) => {
        const thumb = item.annotated_image_url
          ? `<img class="list-thumb" src="${QCApp.escapeHtml(QCApp.mediaUrl(item.annotated_image_url))}" alt="Thumb" />`
          : `<div class="list-thumb" style="display:flex;align-items:center;justify-content:center;font-size:11px;color:var(--text-muted);">IMG</div>`;
        const defectStr =
          item.defect_types && item.defect_types.length
            ? item.defect_types.join(", ")
            : item.defect_count > 0
            ? `พบตำหนิ ${item.defect_count} จุด`
            : "ไม่พบตำหนิ";

        return `
          <a class="list-row" href="result.html?id=${encodeURIComponent(item.id)}">
            ${thumb}
            <div class="list-meta">
              <div class="list-title">${QCApp.escapeHtml(item.product_id || "Unassigned")} · ${QCApp.escapeHtml(item.product_name || item.inspection_code)}</div>
              <div class="list-sub">
                <span>${QCApp.escapeHtml(item.inspection_code)}</span> ·
                <span>${QCApp.escapeHtml(defectStr)}</span>
              </div>
              <div class="list-sub">${QCApp.formatDateTime(item.created_at)}</div>
            </div>
            <span class="badge ${QCApp.badgeClass(item.decision)}">${QCApp.escapeHtml(item.decision)}</span>
          </a>`;
      })
      .join("");
  }
})();
