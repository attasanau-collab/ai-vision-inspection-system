/**
 * Core Configuration, Dual-Mode API Client (Supabase Cloud + Optional Python FastAPI Backend).
 *
 * - On Vercel (HTTPS): Runs natively in Supabase Cloud + Mobile Browser Vision mode
 *   so mobile users can train 10 photos and inspect parts immediately without a PC server!
 * - On Local FastAPI (run.bat) or with custom Backend URL: Uses Python Ultralytics YOLO + OpenCV
 *   and syncs results to Supabase.
 */

window.QCApp = (() => {
  const DEFAULT_SUPABASE_URL = "https://jjcatkhlwxvdnsrifkxp.supabase.co";
  const DEFAULT_SUPABASE_KEY = "sb_publishable_PSPkpueR01EY5s5WNY_fAw_tGUQ1XIG";

  const DEFAULT_SETTINGS = {
    confidence_threshold: "0.35",
    iou_threshold: "0.45",
    active_model: "best.pt",
    defect_classes: JSON.stringify([
      "Scratch",
      "Crack",
      "Dent",
      "Missing Part",
      "Surface Defect",
      "Misalignment",
    ]),
    opencv_canny_low: "60",
    opencv_canny_high: "160",
    opencv_min_area: "120",
    opencv_anomaly_sensitivity: "0.55",
    camera_facing_mode: "environment",
    camera_resolution: "1280x720",
    default_defect_only_mode: "true",
    default_pixels_per_mm: "0",
    default_tolerance_mm: "2.0",
    min_training_images: "10",
  };

  function isHostedOnVercelOrStatic() {
    const host = window.location.hostname || "";
    return host.endsWith(".vercel.app") || window.location.protocol === "file:";
  }

  function getBackendUrl() {
    const saved = (localStorage.getItem("qc_backend_url") || "").trim().replace(/\/+$/, "");
    if (saved) return saved;
    if (isHostedOnVercelOrStatic()) {
      return "";
    }
    return window.location.origin;
  }

  function hasPythonBackend() {
    return Boolean(getBackendUrl());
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

  function getGroqApiKey() {
    return (localStorage.getItem("qc_groq_api_key") || "").trim();
  }

  function setGroqApiKey(key) {
    const clean = (key || "").trim();
    if (clean) localStorage.setItem("qc_groq_api_key", clean);
    else localStorage.removeItem("qc_groq_api_key");
  }

  function getGeminiApiKey() {
    return (localStorage.getItem("qc_gemini_api_key") || "").trim();
  }

  function setGeminiApiKey(key) {
    const clean = (key || "").trim();
    if (clean) localStorage.setItem("qc_gemini_api_key", clean);
    else localStorage.removeItem("qc_gemini_api_key");
  }

  let _serverAiStatusCache = null;
  async function getAIVisionStatus(forceRefresh = false) {
    if (_serverAiStatusCache && !forceRefresh) {
      const localKey = getGroqApiKey() || getGeminiApiKey();
      return {
        ..._serverAiStatusCache,
        local_key_configured: Boolean(localKey),
        ready: Boolean(_serverAiStatusCache.server_key_configured || localKey),
      };
    }
    let serverConfigured = false;
    let groqConfigured = false;
    let endpointAvailable = false;
    let model = "llama-4-scout";
    try {
      const r = await fetch("/api/ai-inspect", { method: "GET" });
      if (r.ok) {
        const j = await r.json();
        endpointAvailable = Boolean(j.available);
        serverConfigured = Boolean(j.server_key_configured);
        groqConfigured = Boolean(j.groq_configured);
        model = j.model || model;
      }
    } catch {
      // local static / FastAPI
    }
    _serverAiStatusCache = {
      endpoint_available: endpointAvailable,
      server_key_configured: serverConfigured,
      groq_configured: groqConfigured,
      model,
    };
    const localKey = getGroqApiKey() || getGeminiApiKey();
    return {
      ..._serverAiStatusCache,
      local_key_configured: Boolean(localKey),
      ready: Boolean(serverConfigured || localKey),
    };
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
      throw new Error("NO_PYTHON_BACKEND");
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
      const msg = data && data.detail ? data.detail : typeof data === "string" && data ? data : `HTTP ${res.status}`;
      throw new Error(msg);
    }
    return data;
  }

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
      throw new Error(`Supabase HTTP ${res.status}: ${txt.slice(0, 180)}`);
    }
    const ct = res.headers.get("content-type") || "";
    return ct.includes("application/json") ? res.json() : null;
  }

  // ------------------------------------------------------------------
  // Cloud/Local Cache Helpers (for Standalone Supabase + Vercel Mode)
  // ------------------------------------------------------------------
  function readLocal(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function writeLocal(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // ignore quota overflow on very large images
    }
  }

  async function cloudGetSettings() {
    const merged = { ...DEFAULT_SETTINGS, ...readLocal("qc_cloud_settings", {}) };
    try {
      const rows = await supabaseRequest("system_settings", "?select=setting_key,setting_value");
      if (Array.isArray(rows)) {
        for (const r of rows) {
          if (r.setting_key && r.setting_key !== "browser_vision_model") {
            merged[r.setting_key] = r.setting_value;
          }
        }
        writeLocal("qc_cloud_settings", merged);
      }
    } catch {
      // fallback to local cache
    }
    let defectClasses = [];
    try {
      defectClasses = JSON.parse(merged.defect_classes || "[]");
    } catch {
      defectClasses = ["Scratch", "Crack", "Dent", "Missing Part", "Surface Defect", "Misalignment"];
    }
    return { settings: merged, defect_classes: defectClasses, models: [] };
  }

  async function cloudSaveSettings(settingsObj) {
    const current = { ...DEFAULT_SETTINGS, ...readLocal("qc_cloud_settings", {}) };
    const upserts = [];
    const now = new Date().toISOString();
    for (const [k, v] of Object.entries(settingsObj || {})) {
      const valStr = typeof v === "object" ? JSON.stringify(v) : String(v);
      current[k] = valStr;
      upserts.push({ setting_key: k, setting_value: valStr, updated_at: now });
    }
    writeLocal("qc_cloud_settings", current);
    try {
      await supabaseRequest("system_settings", "?on_conflict=setting_key", {
        method: "POST",
        headers: { Prefer: "resolution=merge-duplicates,return=minimal" },
        body: JSON.stringify(upserts),
      });
    } catch {
      // local cache persisted even if schema.sql not run yet
    }
    return cloudGetSettings();
  }

  async function cloudGetBrowserModel() {
    try {
      const rows = await supabaseRequest(
        "system_settings",
        "?setting_key=eq.browser_vision_model&select=setting_value&limit=1"
      );
      if (Array.isArray(rows) && rows.length && rows[0].setting_value) {
        const parsed = JSON.parse(rows[0].setting_value);
        writeLocal("qc_browser_model", parsed);
        return parsed;
      }
    } catch {
      // fallback to local
    }
    return readLocal("qc_browser_model", null);
  }

  async function cloudSaveBrowserModel(modelObj) {
    writeLocal("qc_browser_model", modelObj);
    try {
      await supabaseRequest("system_settings", "?on_conflict=setting_key", {
        method: "POST",
        headers: { Prefer: "resolution=merge-duplicates,return=minimal" },
        body: JSON.stringify([
          {
            setting_key: "browser_vision_model",
            setting_value: JSON.stringify(modelObj),
            updated_at: new Date().toISOString(),
          },
        ]),
      });
      return { synced: true };
    } catch (err) {
      return { synced: false, error: err.message };
    }
  }

  async function cloudListTrainingSamples() {
    try {
      const rows = await supabaseRequest("training_samples", "?select=*&order=id.desc");
      if (Array.isArray(rows) && rows.length > 0) {
        return rows.map((r) => ({
          ...r,
          image_url: r.image_data_url || r.image_url || "",
          annotations: Array.isArray(r.annotations) ? r.annotations : [],
        }));
      }
    } catch {
      // fallback to local
    }
    return readLocal("qc_cloud_training_samples", []);
  }

  async function cloudAddTrainingSample(samplePayload) {
    const localList = readLocal("qc_cloud_training_samples", []);
    let saved = {
      id: Date.now(),
      ...samplePayload,
      created_at: new Date().toISOString(),
    };
    let synced = false;
    try {
      const rows = await supabaseRequest("training_samples", "", {
        method: "POST",
        headers: { Prefer: "return=representation" },
        body: JSON.stringify({
          product_id: samplePayload.product_id || "GENERAL",
          sample_type: samplePayload.sample_type || "NG",
          image_name: samplePayload.image_name || "sample.jpg",
          image_data_url: samplePayload.image_data_url || "",
          image_width: samplePayload.image_width || 0,
          image_height: samplePayload.image_height || 0,
          annotations: samplePayload.annotations || [],
          notes: samplePayload.notes || "",
        }),
      });
      if (Array.isArray(rows) && rows[0]) {
        saved = { ...rows[0], image_url: rows[0].image_data_url || samplePayload.image_data_url };
        synced = true;
      }
    } catch {
      // fallback saved in browser cache
    }
    saved.image_url = saved.image_data_url || saved.image_url || "";
    localList.unshift(saved);
    writeLocal("qc_cloud_training_samples", localList.slice(0, 40));
    return { sample: saved, synced };
  }

  async function cloudDeleteTrainingSample(id) {
    const localList = readLocal("qc_cloud_training_samples", []).filter((x) => String(x.id) !== String(id));
    writeLocal("qc_cloud_training_samples", localList);
    try {
      await supabaseRequest("training_samples", `?id=eq.${encodeURIComponent(id)}`, { method: "DELETE" });
    } catch {
      // ignore
    }
  }

  async function cloudListProducts() {
    try {
      const rows = await supabaseRequest("products", "?select=*&order=id.desc");
      if (Array.isArray(rows)) {
        writeLocal("qc_cloud_products", rows);
        return rows;
      }
    } catch {
      // fallback
    }
    return readLocal("qc_cloud_products", []);
  }

  async function cloudSaveProduct(payload, editId = null) {
    const now = new Date().toISOString();
    const record = { ...payload, updated_at: now };
    let synced = false;
    try {
      if (editId) {
        await supabaseRequest("products", `?id=eq.${encodeURIComponent(editId)}`, {
          method: "PATCH",
          headers: { Prefer: "return=minimal" },
          body: JSON.stringify(record),
        });
      } else {
        await supabaseRequest("products", "?on_conflict=product_id", {
          method: "POST",
          headers: { Prefer: "resolution=merge-duplicates,return=minimal" },
          body: JSON.stringify({ ...record, created_at: now }),
        });
      }
      synced = true;
    } catch {
      // fallback local
    }
    const list = readLocal("qc_cloud_products", []);
    const idx = list.findIndex((p) => (editId ? String(p.id) === String(editId) : p.product_id === payload.product_id));
    if (idx >= 0) list[idx] = { ...list[idx], ...record };
    else list.unshift({ id: Date.now(), ...record, created_at: now });
    writeLocal("qc_cloud_products", list);
    return { synced };
  }

  async function cloudDeleteProduct(id) {
    const list = readLocal("qc_cloud_products", []).filter((p) => String(p.id) !== String(id));
    writeLocal("qc_cloud_products", list);
    try {
      await supabaseRequest("products", `?id=eq.${encodeURIComponent(id)}`, { method: "DELETE" });
    } catch {
      // ignore
    }
  }

  async function cloudSaveInspection(record) {
    let saved = { id: record.inspection_code, ...record, synced_supabase: false };
    try {
      const rows = await supabaseRequest("inspection_records", "?on_conflict=inspection_code", {
        method: "POST",
        headers: { Prefer: "resolution=merge-duplicates,return=representation" },
        body: JSON.stringify({
          inspection_code: record.inspection_code,
          product_id: record.product_id || "",
          part_number: record.part_number || "",
          product_name: record.product_name || "",
          material: record.material || "",
          work_order: record.work_order || "",
          original_image_url: record.original_image_url || "",
          annotated_image_url: record.annotated_image_url || "",
          decision: record.decision || "REVIEW",
          decision_reason: record.decision_reason || "",
          model_used: record.model_used || "",
          model_ready: Boolean(record.model_ready),
          defect_count: Number(record.defect_count || 0),
          ok_region_count: Number(record.ok_region_count || 0),
          avg_confidence: Number(record.avg_confidence || 0),
          opencv_summary: record.opencv_analysis || {},
          detections: record.detections || [],
          measurement: record.measurement || {},
          verifications: record.verifications || [],
          processing_time_ms: Number(record.processing_time_ms || 0),
          defect_only_mode: Boolean(record.defect_only_mode),
          created_at: record.created_at,
        }),
      });
      if (Array.isArray(rows) && rows[0]) {
        saved = { ...record, id: rows[0].id || record.inspection_code, synced_supabase: true };
      } else {
        saved.synced_supabase = true;
      }
    } catch {
      // keep locally cached so Result / History still open immediately
    }
    const localHist = readLocal("qc_cloud_inspections", []);
    localHist.unshift(saved);
    writeLocal("qc_cloud_inspections", localHist.slice(0, 30));
    return saved;
  }

  async function cloudListInspections() {
    let sbRows = [];
    try {
      const rows = await supabaseRequest("inspection_records", "?select=*&order=created_at.desc&limit=100");
      if (Array.isArray(rows)) sbRows = rows;
    } catch {
      // ignore
    }
    const localRows = readLocal("qc_cloud_inspections", []);
    const map = new Map();
    for (const r of [...sbRows, ...localRows]) {
      const key = r.inspection_code || String(r.id);
      if (!map.has(key)) map.set(key, { ...r, opencv_analysis: r.opencv_analysis || r.opencv_summary || {} });
    }
    return Array.from(map.values()).sort((a, b) => String(b.created_at || "").localeCompare(String(a.created_at || "")));
  }

  async function cloudGetInspectionById(id) {
    const all = await cloudListInspections();
    return all.find((r) => String(r.id) === String(id) || String(r.inspection_code) === String(id)) || null;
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
    hasPythonBackend,
    getBackendUrl,
    setBackendUrl,
    getSupabaseConfig,
    setSupabaseConfig,
    getGroqApiKey,
    setGroqApiKey,
    getGeminiApiKey,
    setGeminiApiKey,
    getAIVisionStatus,
    mediaUrl,
    apiFetch,
    supabaseRequest,
    cloudGetSettings,
    cloudSaveSettings,
    cloudGetBrowserModel,
    cloudSaveBrowserModel,
    cloudListTrainingSamples,
    cloudAddTrainingSample,
    cloudDeleteTrainingSample,
    cloudListProducts,
    cloudSaveProduct,
    cloudDeleteProduct,
    cloudSaveInspection,
    cloudListInspections,
    cloudGetInspectionById,
    showToast,
    formatDateTime,
    badgeClass,
    escapeHtml,
  };
})();
