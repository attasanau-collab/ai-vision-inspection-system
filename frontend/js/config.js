/**
 * Core Configuration, API Client & Supabase Cloud Client.
 * - Automatically detects local FastAPI origin OR uses user-configured Backend URL (for Vercel HTTPS deployment)
 * - Pre-configured with Supabase Project URL & Publishable Key for cloud sync & remote history viewing
 */

window.QCApp = (() => {
  const DEFAULT_SUPABASE_URL = "https://jjcatkhlwxvdnsrifkxp.supabase.co";
  const DEFAULT_SUPABASE_KEY = "sb_publishable_PSPkpueR01EY5s5WNY_fAw_tGUQ1XIG";

  function isHostedOnVercelOrStatic() {
    const host = window.location.hostname || "";
    return host.endsWith(".vercel.app") || window.location.protocol === "file:";
  }

  function getBackendUrl() {
    const saved = (localStorage.getItem("qc_backend_url") || "").trim().replace(/\/+$/, "");
    if (saved) return saved;
    if (isHostedOnVercelOrStatic()) {
      return ""; // User configures LAN/Tunnel FastAPI URL in Settings when on Vercel
    }
    return window.location.origin;
  }

  function setBackendUrl(url) {
    const clean = (url || "").trim().replace(/\/+$/, "");
    if (clean) localStorage.setItem("qc_backend_url", clean);
    else localStorage.removeItem("qc_backend_url");
  }

  function getSupabaseConfig() {
    return {
      url: (localStorage.getItem("qc_supabase_url") || DEFAULT_SUPABASE_URL).trim().replace(/\/+$/, ""),
      key: (localStorage.getItem("qc_supabase_key") || DEFAULT_SUPABASE_KEY).trim(),
    };
  }

  function setSupabaseConfig(url, key) {
    if (url) localStorage.setItem("qc_supabase_url", url.trim().replace(/\/+$/, ""));
    if (key) localStorage.setItem("qc_supabase_key", key.trim());
  }

  function mediaUrl(path) {
    if (!path) return "";
    if (path.startsWith("http://") || path.startsWith("https://") || path.startsWith("data:")) {
      return path;
    }
    const base = getBackendUrl();
    return base ? `${base}${path.startsWith("/") ? "" : "/"}${path}` : path;
  }

  async function apiFetch(path, options = {}) {
    const base = getBackendUrl();
    if (!base) {
      throw new Error(
        "ยังไม่ได้เชื่อมต่อ Backend Python (FastAPI) — กรุณาตั้งค่า Backend Server URL ในหน้า Settings หรือเปิดผ่านเซิร์ฟเวอร์ FastAPI ในวง Wi-Fi"
      );
    }
    const url = `${base}${path}`;
    const res = await fetch(url, options);
    const contentType = res.headers.get("content-type") || "";
    let data = null;
    if (contentType.includes("application/json")) {
      data = await res.json();
    } else {
      data = await res.text();
    }
    if (!res.ok) {
      const msg = (data && data.detail) ? data.detail : (typeof data === "string" && data ? data : `HTTP ${res.status}`);
      throw new Error(msg);
    }
    return data;
  }

  // Direct Supabase REST fallback / sync (works even on Vercel when local PC backend is offline)
  async function supabaseRequest(table, query = "", options = {}) {
    const { url, key } = getSupabaseConfig();
    if (!url || !key) throw new Error("Supabase is not configured.");
    const headers = {
      apikey: key,
      Authorization: `Bearer ${key}`,
      "Content-Type": "application/json",
      ...(options.headers || {}),
    };
    const res = await fetch(`${url}/rest/v1/${table}${query}`, {
      ...options,
      headers,
    });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(`Supabase HTTP ${res.status}: ${txt.slice(0, 140)}`);
    }
    const ct = res.headers.get("content-type") || "";
    return ct.includes("application/json") ? res.json() : null;
  }

  function showToast(message, type = "info", duration = 3500) {
    let box = document.getElementById("qc-toast-container");
    if (!box) {
      box = document.createElement("div");
      box.id = "qc-toast-container";
      box.className = "toast-container";
      document.body.appendChild(box);
    }
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    box.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s ease";
      setTimeout(() => el.remove(), 260);
    }, duration);
  }

  function formatDateTime(iso) {
    if (!iso) return "-";
    try {
      const d = new Date(iso);
      return d.toLocaleString("th-TH", {
        year: "numeric",
        month: "short",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return iso;
    }
  }

  function badgeClass(status) {
    const s = String(status || "").toUpperCase();
    if (s === "OK" || s === "PASS") return "badge-ok";
    if (s === "NG" || s === "NOK" || s === "FAIL") return "badge-ng";
    if (s === "REVIEW" || s === "WARNING") return "badge-review";
    return "badge-neutral";
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  return {
    DEFAULT_SUPABASE_URL,
    DEFAULT_SUPABASE_KEY,
    isHostedOnVercelOrStatic,
    getBackendUrl,
    setBackendUrl,
    getSupabaseConfig,
    setSupabaseConfig,
    mediaUrl,
    apiFetch,
    supabaseRequest,
    showToast,
    formatDateTime,
    badgeClass,
    escapeHtml,
  };
})();
