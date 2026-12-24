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

  const DEFAULT_DEFECT_TAXONOMY = [
    { code: "CRACK", label_th: "รอยแตก / ร้าว", default_severity: "HIGH" },
    { code: "MISSING_PART", label_th: "ชิ้นส่วนขาดหาย", default_severity: "HIGH" },
    { code: "SCRATCH", label_th: "รอยขีดข่วน", default_severity: "MEDIUM" },
    { code: "DEFORMATION", label_th: "เสียรูป / บุบ / บิดงอ", default_severity: "HIGH" },
    { code: "HOLE_MISALIGNMENT", label_th: "รู/ตำแหน่งเยื้องศูนย์", default_severity: "MEDIUM" },
    { code: "ASSEMBLY_MISSING", label_th: "ประกอบไม่ครบ", default_severity: "HIGH" },
    { code: "CORROSION_SURFACE", label_th: "สนิม / ผิวผิดปกติ / คราบ", default_severity: "MEDIUM" },
    { code: "OTHER_DEFECT", label_th: "ตำหนิอื่นๆ", default_severity: "MEDIUM" },
  ];

  const DEFECT_ALIASES = {
    crack: "CRACK",
    fracture: "CRACK",
    broken: "CRACK",
    "missing part": "MISSING_PART",
    missing_part: "MISSING_PART",
    incomplete: "MISSING_PART",
    tear: "MISSING_PART",
    scratch: "SCRATCH",
    dent: "DEFORMATION",
    deformation: "DEFORMATION",
    bent: "DEFORMATION",
    misalignment: "HOLE_MISALIGNMENT",
    "hole misalignment": "HOLE_MISALIGNMENT",
    hole_misalignment: "HOLE_MISALIGNMENT",
    "assembly missing": "ASSEMBLY_MISSING",
    assembly_missing: "ASSEMBLY_MISSING",
    corrosion: "CORROSION_SURFACE",
    "surface defect": "CORROSION_SURFACE",
    surface_defect: "CORROSION_SURFACE",
    corrosion_surface: "CORROSION_SURFACE",
    rust: "CORROSION_SURFACE",
    other: "OTHER_DEFECT",
    other_defect: "OTHER_DEFECT",
  };

  function normalizeDefectCode(rawLabel) {
    const clean = String(rawLabel || "").trim();
    if (!clean) return "OTHER_DEFECT";
    const low = clean.toLowerCase().replace(/[-_]/g, " ").trim();
    if (DEFECT_ALIASES[low]) return DEFECT_ALIASES[low];
    return clean.toUpperCase().replace(/[\s-]+/g, "_");
  }

  function getActiveTaxonomy(customClasses = []) {
    const base = DEFAULT_DEFECT_TAXONOMY.map((x) => x.code);
    for (const c of customClasses || []) {
      const norm = normalizeDefectCode(c);
      if (norm && !base.includes(norm)) base.push(norm);
    }
    return base;
  }

  const DEFAULT_SETTINGS = {
    confidence_threshold: "0.35",
    iou_threshold: "0.45",
    active_model: "best.pt",
    defect_classes: JSON.stringify(DEFAULT_DEFECT_TAXONOMY.map((x) => x.code)),
    opencv_canny_low: "60",
    opencv_canny_high: "160",
    opencv_min_area: "120",
    opencv_anomaly_sensitivity: "0.55",
    patchcore_threshold: "1.25",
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
      defectClasses = getActiveTaxonomy(JSON.parse(merged.defect_classes || "[]"));
    } catch {
      defectClasses = getActiveTaxonomy([]);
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

  async function cloudSaveBrowserModel(modelObj, productId = "GENERAL") {
    const pid = (productId || modelObj?.product_id || "GENERAL").trim() || "GENERAL";
    const existing = readLocal("qc_browser_model", null);
    const productModels = existing && existing.product_models ? { ...existing.product_models } : {};
    if (existing && !existing.product_models && existing.ok_tile_banks) {
      productModels[existing.product_id || "GENERAL"] = existing;
    }
    productModels[pid] = { ...modelObj, product_id: pid };

    const wrapped = {
      ...modelObj,
      product_id: pid,
      product_models: productModels,
    };
    writeLocal("qc_browser_model", wrapped);
    try {
      await supabaseRequest("system_settings", "?on_conflict=setting_key", {
        method: "POST",
        headers: { Prefer: "resolution=merge-duplicates,return=minimal" },
        body: JSON.stringify([
          {
            setting_key: "browser_vision_model",
            setting_value: JSON.stringify(wrapped),
            updated_at: new Date().toISOString(),
          },
        ]),
      });
      return { synced: true };
    } catch (err) {
      return { synced: false, error: err.message };
    }
  }

  async function cloudSetPrimarySample(sampleId, productId = "GENERAL") {
    const pid = (productId || "GENERAL").trim() || "GENERAL";
    const list = readLocal("qc_cloud_training_samples", []);
    for (const s of list) {
      if ((s.product_id || "GENERAL").trim() === pid && String(s.sample_type || "OK").toUpperCase() === "OK") {
        s.is_primary = String(s.id) === String(sampleId);
        if (s.is_primary && !String(s.notes || "").includes("[PRIMARY]")) {
          s.notes = `[PRIMARY] ${s.notes || ""}`.trim();
        } else if (!s.is_primary && String(s.notes || "").includes("[PRIMARY]")) {
          s.notes = String(s.notes).replace(/\[PRIMARY\]\s*/g, "").trim();
        }
      }
    }
    writeLocal("qc_cloud_training_samples", list);
    try {
      await supabaseRequest("training_samples", `?id=eq.${encodeURIComponent(sampleId)}`, {
        method: "PATCH",
        headers: { Prefer: "return=minimal" },
        body: JSON.stringify({ notes: "[PRIMARY] Primary Reference OK" }),
      });
    } catch {
      // local cache already updated
    }
  }

  async function cloudListTrainingSamples() {
    try {
      const rows = await supabaseRequest("training_samples", "?select=*&order=id.desc");
      if (Array.isArray(rows) && rows.length > 0) {
        return rows.map((r) => ({
          ...r,
          image_url: r.image_data_url || r.image_url || "",
          dataset_status: r.dataset_status || (String(r.notes || "").includes("[PENDING_REVIEW]") ? "PENDING_REVIEW" : "VERIFIED"),
          camera_angle: r.camera_angle || "Front",
          is_primary: Boolean(r.is_primary || String(r.notes || "").includes("[PRIMARY]")),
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

  // ------------------------------------------------------------------
  // Training Feedback Loop & Model Version Management (Cloud + Local)
  // ------------------------------------------------------------------
  async function cloudSubmitFeedbackSample(record) {
    const pid = (record.product_id || "GENERAL").trim() || "GENERAL";
    const aiProposals = (record.ai_vision_judge?.defects || [])
      .filter((d) => Array.isArray(d.proposed_bbox) && d.proposed_bbox.length === 4)
      .map((d) => ({
        status_tag: "NOK",
        class_name: normalizeDefectCode(d.type),
        bbox: d.proposed_bbox,
        source: "ai_vision_proposal",
        severity: d.severity || "MEDIUM",
        description: d.description || "",
      }));

    const samplePayload = {
      product_id: pid,
      sample_type: record.decision === "OK" ? "OK" : "NG",
      dataset_status: "PENDING_REVIEW",
      camera_angle: record.camera_angle || "Front",
      image_name: `${record.inspection_code || Date.now()}.jpg`,
      image_data_url: record.original_image_url || "",
      image_width: record.opencv_analysis?.image_width || 0,
      image_height: record.opencv_analysis?.image_height || 0,
      roi_bbox: record.opencv_analysis?.fg_bbox || [],
      ai_pre_annotations: aiProposals,
      annotations: aiProposals,
      source_inspection_code: record.inspection_code || "",
      notes: `[PENDING_REVIEW] From ${record.inspection_code || "Inspect"} (${record.decision})`,
    };
    return cloudAddTrainingSample(samplePayload);
  }

  async function cloudVerifyTrainingSample(sampleId, { sample_type, product_id, annotations, notes }) {
    const list = readLocal("qc_cloud_training_samples", []);
    const cleanType = String(sample_type || "OK").toUpperCase();
    const cleanNotes = String(notes || "").replace(/\[PENDING_REVIEW\]\s*/g, "").trim() || `Verified ${cleanType}`;
    const idx = list.findIndex((x) => String(x.id) === String(sampleId));
    if (idx >= 0) {
      list[idx] = {
        ...list[idx],
        sample_type: cleanType,
        product_id: (product_id || list[idx].product_id || "GENERAL").trim() || "GENERAL",
        dataset_status: "VERIFIED",
        annotations: Array.isArray(annotations) ? annotations : list[idx].annotations || [],
        notes: cleanNotes,
      };
      writeLocal("qc_cloud_training_samples", list);
    }
    try {
      await supabaseRequest("training_samples", `?id=eq.${encodeURIComponent(sampleId)}`, {
        method: "PATCH",
        headers: { Prefer: "return=minimal" },
        body: JSON.stringify({
          sample_type: cleanType,
          product_id: (product_id || "GENERAL").trim() || "GENERAL",
          annotations: Array.isArray(annotations) ? annotations : [],
          notes: cleanNotes,
        }),
      });
    } catch {
      // local cache updated
    }
    return idx >= 0 ? list[idx] : null;
  }

  function cloudListModelVersions(productId = null) {
    const all = readLocal("qc_model_versions", []);
    const filtered = productId ? all.filter((m) => m.product_id === productId) : all;
    return filtered.sort((a, b) => String(b.created_at || "").localeCompare(String(a.created_at || "")));
  }

  async function cloudRegisterModelVersion(modelObj, { productId = "GENERAL", productCategory = "GENERAL", modelType = "patchcore", datasetVersion = "ds-1", trainingParams = {} } = {}) {
    const pid = (productId || "GENERAL").trim() || "GENERAL";
    const all = readLocal("qc_model_versions", []);
    const existingForProd = all.filter((m) => m.product_id === pid && m.model_type === modelType);
    const hasApprovedActive = existingForProd.some((m) => m.is_active && m.approval_status === "APPROVED");
    const nextVerNum = existingForProd.length + 1;
    const version = `v${nextVerNum}.0`;
    const modelId = `${modelType}_${pid.replace(/[^a-zA-Z0-9_-]/g, "_")}_${version}_${Date.now().toString(36).slice(-4)}`;

    // NEVER silently replace an already-approved active production model!
    const autoActivateFirst = !hasApprovedActive;
    const entry = {
      model_id: modelId,
      product_id: pid,
      product_category: productCategory || "GENERAL",
      model_type: modelType,
      version,
      dataset_version: datasetVersion,
      training_params: trainingParams,
      validation_metrics: {},
      approval_status: autoActivateFirst ? "APPROVED" : "CANDIDATE",
      is_active: autoActivateFirst,
      created_at: new Date().toISOString(),
      model_payload: modelObj,
    };
    all.unshift(entry);
    writeLocal("qc_model_versions", all.slice(0, 20));

    // Only write to active browser model store if this is the first model (no active model yet)
    if (autoActivateFirst) {
      await cloudSaveBrowserModel({ ...modelObj, model_id: modelId, model_version: version }, pid);
    }
    return entry;
  }

  async function cloudApproveModelVersion(modelId) {
    const all = readLocal("qc_model_versions", []);
    const target = all.find((m) => m.model_id === modelId);
    if (!target) throw new Error("Model version not found");
    for (const m of all) {
      if (m.product_id === target.product_id && m.model_type === target.model_type) {
        if (m.model_id === modelId) {
          m.approval_status = "APPROVED";
          m.is_active = true;
        } else if (m.is_active) {
          m.is_active = false;
          m.approval_status = "ARCHIVED";
        }
      }
    }
    writeLocal("qc_model_versions", all);
    if (target.model_payload) {
      await cloudSaveBrowserModel({ ...target.model_payload, model_id: target.model_id, model_version: target.version }, target.product_id);
    }
    return target;
  }

  async function cloudSaveValidationMetrics(modelId, metrics) {
    const all = readLocal("qc_model_versions", []);
    const target = all.find((m) => m.model_id === modelId);
    if (target) {
      target.validation_metrics = { ...metrics, validated_at: new Date().toISOString() };
      writeLocal("qc_model_versions", all);
    }
    return target;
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

  function buildSupabaseInspectionPayload(record) {
    const createdAt = record.created_at || new Date().toISOString();
    const cvObj = { ...(record.opencv_analysis || record.opencv_summary || {}) };
    if (record.score != null) cvObj.contract_score = Number(record.score);
    if (record.threshold != null) cvObj.contract_threshold = Number(record.threshold);
    if (record.heatmap_url || record.heatmap_image_url) {
      cvObj.heatmap_image_url = record.heatmap_url || record.heatmap_image_url;
    }
    if (record.foreground_debug_url) {
      cvObj.foreground_debug_url = record.foreground_debug_url;
    }
    const avgConf =
      record.avg_confidence != null && Number(record.avg_confidence) > 0
        ? Number(record.avg_confidence)
        : record.score != null
        ? Number(record.score)
        : 0;

    return {
      inspection_code: record.inspection_code || `QC-${Date.now()}`,
      product_id: record.product_id || "",
      part_number: record.part_number || "",
      product_name: record.product_name || "",
      material: record.material || "",
      work_order: record.work_order || "",
      original_image_path: record.original_image_path || "browser-capture",
      annotated_image_path: record.annotated_image_path || "browser-annotated",
      original_image_url: record.original_image_url || "",
      annotated_image_url: record.annotated_image_url || "",
      decision: record.decision || "REVIEW",
      decision_reason: record.decision_reason || "",
      model_used: record.model_used || "",
      model_ready: Boolean(record.model_ready),
      defect_count: Number(record.defect_count || 0),
      ok_region_count: Number(record.ok_region_count || 0),
      avg_confidence: avgConf,
      opencv_summary: cvObj,
      detections: record.detections || record.boxes || [],
      measurement: record.measurement || {},
      verifications: record.verifications || [],
      processing_time_ms: Number(record.processing_time_ms || 0),
      defect_only_mode: Boolean(record.defect_only_mode ?? true),
      created_at: createdAt,
    };
  }

  async function supabaseUpsertInspection(record) {
    const payload = buildSupabaseInspectionPayload(record);
    let useConflict = true;
    let lastError = "";

    for (let attempt = 0; attempt < 8; attempt++) {
      try {
        const query = useConflict ? "?on_conflict=inspection_code" : "";
        const prefer = useConflict
          ? "resolution=merge-duplicates,return=representation"
          : "return=representation";
        const rows = await supabaseRequest("inspection_records", query, {
          method: "POST",
          headers: { Prefer: prefer },
          body: JSON.stringify(payload),
        });
        return { ok: true, row: Array.isArray(rows) && rows[0] ? rows[0] : null };
      } catch (err) {
        const msg = String(err?.message || "");
        lastError = msg;

        // 1) Missing column in this Supabase schema -> strip and retry
        const missPgrst = msg.match(/Could not find the '([^']+)' column/i);
        const missPg = msg.match(/column\s+(?:[a-z0-9_]+\.)?"?([a-z0-9_]+)"?\s+does not exist/i);
        const missingCol = (missPgrst && missPgrst[1]) || (missPg && missPg[1]);
        if (missingCol && Object.prototype.hasOwnProperty.call(payload, missingCol)) {
          delete payload[missingCol];
          continue;
        }

        // 2) Legacy NOT NULL column in pre-existing Supabase table -> fill safe default and retry
        const nullMatch = msg.match(/null value in column \\?"([^"\\]+)\\?"/i);
        if (nullMatch && nullMatch[1]) {
          const col = nullMatch[1];
          payload[col] = col.endsWith("_at") ? new Date().toISOString() : "";
          continue;
        }

        // 3) CHECK constraint on decision (e.g. legacy table only allows OK/NG/REVIEW) -> map NOT_VERIFIED -> REVIEW
        if (/check constraint|23514/i.test(msg) && payload.decision === "NOT_VERIFIED") {
          payload.opencv_summary = { ...(payload.opencv_summary || {}), raw_decision: "NOT_VERIFIED" };
          payload.decision = "REVIEW";
          continue;
        }

        // 4) No unique constraint on inspection_code -> fall back to plain POST
        if (useConflict && /no unique|ON CONFLICT/i.test(msg)) {
          useConflict = false;
          continue;
        }

        break;
      }
    }
    return { ok: false, error: lastError };
  }

  function upsertLocalInspection(saved) {
    const localHist = readLocal("qc_cloud_inspections", []);
    const key = saved.inspection_code || String(saved.id);
    const idx = localHist.findIndex((x) => (x.inspection_code || String(x.id)) === key);
    if (idx >= 0) {
      localHist[idx] = { ...localHist[idx], ...saved };
    } else {
      localHist.unshift(saved);
    }
    writeLocal("qc_cloud_inspections", localHist.slice(0, 40));
  }

  async function cloudSaveInspection(record) {
    const normalized = {
      ...record,
      inspection_code: record.inspection_code || `QC-${Date.now()}`,
      created_at: record.created_at || new Date().toISOString(),
    };
    let saved = { id: normalized.inspection_code, ...normalized, synced_supabase: false };
    const res = await supabaseUpsertInspection(normalized);
    if (res.ok) {
      saved = {
        ...normalized,
        id: (res.row && res.row.id) || normalized.id || normalized.inspection_code,
        synced_supabase: true,
      };
    } else {
      saved.sync_error = res.error;
    }
    upsertLocalInspection(saved);
    return saved;
  }

  async function cloudUpdateInspectionDecision(record, newDecision, updates = {}) {
    const cleanDecision = String(newDecision || "REVIEW").toUpperCase();
    const now = new Date().toISOString();
    const prevCv = { ...(record.opencv_analysis || record.opencv_summary || {}) };
    prevCv.operator_override = {
      previous_decision: record.decision || "REVIEW",
      confirmed_decision: cleanDecision,
      updated_at: now,
    };

    const updated = {
      ...record,
      ...updates,
      decision: cleanDecision,
      decision_reason:
        updates.decision_reason ||
        (cleanDecision === "OK"
          ? `ผู้ตรวจสอบหน้างานยืนยันผ่านมาตรฐาน (OK)${record.score != null ? ` · PatchCore score ${Number(record.score).toFixed(3)}` : ""}`
          : `ผู้ตรวจสอบหน้างานยืนยันพบตำหนิ / ไม่ผ่านมาตรฐาน (NG)${record.score != null ? ` · PatchCore score ${Number(record.score).toFixed(3)}` : ""}`),
      defect_count:
        updates.defect_count != null
          ? Number(updates.defect_count)
          : cleanDecision === "OK"
          ? 0
          : Math.max(1, Number(record.defect_count || 0)),
      ok_region_count:
        updates.ok_region_count != null
          ? Number(updates.ok_region_count)
          : cleanDecision === "OK"
          ? Math.max(1, Number(record.ok_region_count || 0))
          : 0,
      opencv_analysis: prevCv,
      opencv_summary: prevCv,
    };

    return cloudSaveInspection(updated);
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
      if (!map.has(key)) {
        const cv = r.opencv_analysis || r.opencv_summary || {};
        map.set(key, {
          ...r,
          opencv_analysis: cv,
          score: r.score ?? cv.contract_score ?? null,
          threshold: r.threshold ?? cv.contract_threshold ?? null,
        });
      }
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
    DEFAULT_DEFECT_TAXONOMY,
    normalizeDefectCode,
    getActiveTaxonomy,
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
    cloudSubmitFeedbackSample,
    cloudVerifyTrainingSample,
    cloudDeleteTrainingSample,
    cloudSetPrimarySample,
    cloudListModelVersions,
    cloudRegisterModelVersion,
    cloudApproveModelVersion,
    cloudSaveValidationMetrics,
    cloudListProducts,
    cloudSaveProduct,
    cloudDeleteProduct,
    cloudSaveInspection,
    cloudUpdateInspectionDecision,
    cloudListInspections,
    cloudGetInspectionById,
    showToast,
    formatDateTime,
    badgeClass,
    escapeHtml,
  };
})();
