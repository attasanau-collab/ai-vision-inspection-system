/**
 * Vercel Serverless Function: /api/ai-inspect
 * Dual-Role Vision Endpoint (Server-Side Environment Variables ONLY — NEVER exposed to Frontend):
 *   Supported Verified Vision Models (checked in order):
 *     1) OpenAI GPT Vision: gpt-4o-mini (OPENAI_API_KEY)
 *     2) Groq Vision: meta-llama/llama-4-scout-17b-16e-instruct (GROQ_API_KEY)
 *     3) Google Gemini Vision: gemini-2.5-flash (GEMINI_API_KEY)
 *
 * Returns strict Structured JSON with:
 *   - Shared Defect Taxonomy normalization (CRACK, MISSING_PART, SCRATCH, DEFORMATION,
 *     HOLE_MISALIGNMENT, ASSEMBLY_MISSING, CORROSION_SURFACE, OTHER_DEFECT + custom classes)
 *   - Proposed Bounding Boxes (`proposed_bbox: [x1,y1,x2,y2]` normalized 0..1 on Original Image)
 *     explicitly tagged `source: "ai_vision_proposal"` (NEVER labeled as YOLO detection!)
 */

const OPENAI_MODEL = "gpt-4o-mini";
const GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct";
const GEMINI_MODEL = "gemini-2.5-flash";

const DEFAULT_TAXONOMY = [
  "CRACK",
  "MISSING_PART",
  "SCRATCH",
  "DEFORMATION",
  "HOLE_MISALIGNMENT",
  "ASSEMBLY_MISSING",
  "CORROSION_SURFACE",
  "OTHER_DEFECT",
];

const ALIASES = {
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

function normalizeCode(raw) {
  const clean = String(raw || "").trim();
  if (!clean) return "OTHER_DEFECT";
  const low = clean.toLowerCase().replace(/[-_]/g, " ").trim();
  if (ALIASES[low]) return ALIASES[low];
  return clean.toUpperCase().replace(/[\s-]+/g, "_");
}

function stripDataUrlPrefix(dataUrl) {
  if (!dataUrl || typeof dataUrl !== "string") return null;
  const match = dataUrl.match(/^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/);
  if (!match) return null;
  return { mimeType: match[1], data: match[2] };
}

function clampBbox(arr) {
  if (!Array.isArray(arr) || arr.length !== 4) return null;
  let [x1, y1, x2, y2] = arr.map((v) => Number(v));
  if (![x1, y1, x2, y2].every((v) => Number.isFinite(v))) return null;
  // Convert 0..1000 or 0..100 percentages if model returned non-unit scale
  if (Math.max(x1, y1, x2, y2) > 1.05) {
    const div = Math.max(x1, y1, x2, y2) <= 100.5 ? 100 : 1000;
    x1 /= div; y1 /= div; x2 /= div; y2 /= div;
  }
  const nx1 = Math.max(0, Math.min(0.98, Math.min(x1, x2)));
  const ny1 = Math.max(0, Math.min(0.98, Math.min(y1, y2)));
  const nx2 = Math.max(nx1 + 0.02, Math.min(1, Math.max(x1, x2)));
  const ny2 = Math.max(ny1 + 0.02, Math.min(1, Math.max(y1, y2)));
  return [Number(nx1.toFixed(4)), Number(ny1.toFixed(4)), Number(nx2.toFixed(4)), Number(ny2.toFixed(4))];
}

function buildJudgePrompt({ productInfo, productStandard, defectCriteria, tolerance, cameraAngle, criticalZones, cvContext, refOkCount, refNgCount, hasPreprocessed }) {
  const taxonomy = Array.from(new Set([...DEFAULT_TAXONOMY, ...(Array.isArray(defectCriteria) ? defectCriteria.map(normalizeCode) : [])]));
  const infoLines = [
    productInfo?.product_id ? `Product ID: ${productInfo.product_id}` : "Product ID: (not specified)",
    productInfo?.product_name ? `Product Name: ${productInfo.product_name}` : null,
    productStandard?.product_category ? `Category: ${productStandard.product_category}` : null,
    productInfo?.part_number ? `Part Number: ${productInfo.part_number}` : null,
    productInfo?.material ? `Material: ${productInfo.material}` : null,
    cameraAngle ? `Inspection Angle / Camera View: ${cameraAngle}` : null,
    productStandard?.standard_width_mm ? `Standard Size: ${productStandard.standard_width_mm} x ${productStandard.standard_height_mm || "?"} mm` : null,
    tolerance != null ? `Tolerance: +/- ${tolerance} mm` : null,
    Array.isArray(criticalZones) && criticalZones.length ? `Critical Inspection Zones: ${criticalZones.map((z) => z.name || JSON.stringify(z)).join(", ")}` : null,
    productStandard?.notes ? `QA Notes: ${productStandard.notes}` : null,
    `Allowed Defect Taxonomy Codes: ${taxonomy.join(", ")}`,
  ].filter(Boolean);

  const imageMap = ["Image 1: Original Inspection Image (target industrial part to inspect; all proposed_bbox coordinates MUST be normalized [x1,y1,x2,y2] in 0..1 on Image 1)."];
  let idx = 2;
  if (hasPreprocessed) imageMap.push(`Image ${idx++}: Preprocessed / Part-Only ROI Crop.`);
  for (let i = 0; i < refOkCount; i++) imageMap.push(`Image ${idx++}: Reference OK Image #${i + 1} (GOOD standard part for same Product ID).`);
  for (let i = 0; i < refNgCount; i++) imageMap.push(`Image ${idx++}: Reference NG Image #${i + 1} (known DEFECTIVE example).`);

  const cvHint = cvContext
    ? `Auxiliary CV Signals (cross-check only — judge strictly from visual evidence): Sharpness=${cvContext.sharpness ?? "n/a"}, Brightness=${cvContext.brightness ?? "n/a"}, PatchCore Raw=${cvContext.score ?? "n/a"}/${cvContext.threshold ?? "n/a"}.`
    : "";

  return `You are a Senior Industrial Multi-Part QC AI Vision Judge.
Inspect ONLY the target part in Image 1 (ignoring table, floor, hands, background clutter, shadows), comparing against any Reference OK/NG images.

PRODUCT REGISTRY CONTEXT:
${infoLines.join("\n")}

ATTACHED IMAGES:
${imageMap.join("\n")}
${cvHint}

STRICT RULES:
- Classify any real visible defect ONLY using Allowed Defect Taxonomy Codes above.
- For each visible defect, provide an approximate normalized bounding box "proposed_bbox": [x1, y1, x2, y2] in 0.0 to 1.0 relative to Image 1 (Original Image) so operators can inspect and pre-annotate it.
- NEVER invent defects that are not clearly visible. Lighting/angle/background differences are NOT defects.
- If image is blurry, occluded, or unclear, return "assessment": "UNCERTAIN", "confidence": 0.0, "image_quality": "POOR".
- Write Thai explanations concisely in reasoning_summary, description, location_description, evidence, uncertainties, and advisory_summary_th.

Return ONLY valid JSON:
{
  "assessment": "OK" | "NOK" | "UNCERTAIN",
  "confidence": 0.0,
  "product_identified": true | false,
  "product_type": "ประเภทชิ้นงานภาษาไทย",
  "defects": [
    {
      "type": "CRACK | MISSING_PART | SCRATCH | DEFORMATION | HOLE_MISALIGNMENT | ASSEMBLY_MISSING | CORROSION_SURFACE | OTHER_DEFECT",
      "severity": "LOW | MEDIUM | HIGH",
      "description": "คำอธิบายตำหนิภาษาไทย",
      "location_description": "ตำแหน่งบนชิ้นงาน",
      "proposed_bbox": [0.25, 0.30, 0.45, 0.50]
    }
  ],
  "completeness": "COMPLETE" | "INCOMPLETE" | "UNKNOWN",
  "image_quality": "GOOD" | "FAIR" | "POOR",
  "reasoning_summary": "สรุปเหตุผลภาษาไทยกระชับ",
  "evidence": ["หลักฐานที่มองเห็นจริง"],
  "uncertainties": [],
  "advisory_summary_th": "คำอธิบายเสริมและคำแนะนำหน้างาน 1-2 ประโยค"
}`;
}

function sanitizeJudgeResult(raw, provider, modelName) {
  let assessment = String(raw?.assessment || "UNCERTAIN").trim().toUpperCase();
  if (assessment === "NG") assessment = "NOK";
  if (!["OK", "NOK", "UNCERTAIN"].includes(assessment)) assessment = "UNCERTAIN";

  let confidence = Number(raw?.confidence);
  if (!Number.isFinite(confidence)) confidence = 0;
  confidence = Number(Math.max(0, Math.min(1, confidence)).toFixed(4));

  let completeness = String(raw?.completeness || "UNKNOWN").trim().toUpperCase();
  if (!["COMPLETE", "INCOMPLETE", "UNKNOWN"].includes(completeness)) completeness = "UNKNOWN";

  let image_quality = String(raw?.image_quality || "FAIR").trim().toUpperCase();
  if (!["GOOD", "FAIR", "POOR"].includes(image_quality)) image_quality = "FAIR";

  const defects = Array.isArray(raw?.defects)
    ? raw.defects
        .filter((d) => d && (d.type || d.description))
        .map((d) => ({
          type: normalizeCode(d.type),
          severity: ["LOW", "MEDIUM", "HIGH"].includes(String(d.severity || "").toUpperCase())
            ? String(d.severity).toUpperCase()
            : "MEDIUM",
          description: String(d.description || "").trim(),
          location_description: String(d.location_description || "บนตัวชิ้นงาน").trim(),
          proposed_bbox: clampBbox(d.proposed_bbox || d.bbox),
          source: "ai_vision_proposal", // STRICT source tag — NEVER mixed with YOLO!
        }))
    : [];

  const evidence = Array.isArray(raw?.evidence) ? raw.evidence.map((e) => String(e).trim()).filter(Boolean) : [];
  const uncertainties = Array.isArray(raw?.uncertainties) ? raw.uncertainties.map((u) => String(u).trim()).filter(Boolean) : [];

  if (assessment === "NOK" && defects.length === 0 && completeness !== "INCOMPLETE") {
    assessment = "UNCERTAIN";
    uncertainties.push("AI Vision ระบุ NOK แต่ไม่พบหลักฐานตำหนิชัดเจน");
  }
  if (image_quality === "POOR" && assessment === "OK") {
    assessment = "UNCERTAIN";
    confidence = Math.min(confidence, 0.4);
    uncertainties.push("คุณภาพภาพต่ำ (POOR)");
  }
  if (assessment === "UNCERTAIN") confidence = Math.min(confidence, 0.5);

  const reasoning = String(raw?.reasoning_summary || "").trim() || (
    assessment === "OK"
      ? "ชิ้นงานมีลักษณะสมบูรณ์ ไม่พบตำหนิที่มองเห็นได้"
      : assessment === "NOK"
      ? "พบความผิดปกติหรือความไม่สมบูรณ์บนชิ้นงาน"
      : "ไม่สามารถประเมินได้อย่างมั่นใจจากภาพนี้"
  );

  return {
    available: true,
    status: "AVAILABLE",
    source: "ai_vision_proposal",
    provider,
    model: modelName,
    assessment,
    confidence,
    product_identified: Boolean(raw?.product_identified ?? (assessment !== "UNCERTAIN")),
    product_type: String(raw?.product_type || "").trim(),
    defects,
    completeness,
    image_quality,
    reasoning_summary: reasoning,
    evidence,
    uncertainties,
    advisory_summary_th: String(raw?.advisory_summary_th || reasoning).trim(),
    is_decision_maker: false,
  };
}

async function runOpenAICompatibleJudge(endpoint, apiKey, modelName, provider, promptText, imageDataUrls) {
  const content = [{ type: "text", text: promptText }];
  for (const url of imageDataUrls) content.push({ type: "image_url", image_url: { url } });
  const r = await fetch(endpoint, {
    method: "POST",
    headers: { Authorization: `Bearer ${apiKey}`, "Content-Type": "application/json" },
    body: JSON.stringify({
      model: modelName,
      temperature: 0.1,
      max_tokens: 1000,
      response_format: { type: "json_object" },
      messages: [{ role: "user", content }],
    }),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(data?.error?.message || `${provider} HTTP ${r.status}`);
  const text = data?.choices?.[0]?.message?.content;
  if (!text) throw new Error(`Empty ${provider} response`);
  return sanitizeJudgeResult(JSON.parse(text), provider, modelName);
}

async function runGeminiJudge(apiKey, promptText, parsedImages) {
  const parts = [{ text: promptText }];
  for (const img of parsedImages) parts.push({ inline_data: { mime_type: img.mimeType, data: img.data } });
  const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_MODEL}:generateContent?key=${encodeURIComponent(apiKey)}`;
  const r = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      contents: [{ role: "user", parts }],
      generationConfig: { temperature: 0.1, responseMimeType: "application/json" },
    }),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(data?.error?.message || `Gemini HTTP ${r.status}`);
  const text = data?.candidates?.[0]?.content?.parts?.[0]?.text;
  if (!text) throw new Error("Empty Gemini response");
  return sanitizeJudgeResult(JSON.parse(text), "gemini", GEMINI_MODEL);
}

module.exports = async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (req.method === "OPTIONS") return res.status(200).end();

  const serverOpenAI = (process.env.OPENAI_API_KEY || "").trim();
  const serverGroq = (process.env.GROQ_API_KEY || "").trim();
  const serverGemini = (process.env.GEMINI_API_KEY || "").trim();

  if (req.method === "GET") {
    return res.status(200).json({
      available: true,
      role: "ai_vision_judge_and_advisory",
      is_decision_maker: false,
      openai_configured: Boolean(serverOpenAI),
      groq_configured: Boolean(serverGroq),
      gemini_configured: Boolean(serverGemini),
      server_key_configured: Boolean(serverOpenAI || serverGroq || serverGemini),
      model: serverOpenAI ? OPENAI_MODEL : serverGroq ? GROQ_MODEL : serverGemini ? GEMINI_MODEL : "NOT_CONFIGURED",
    });
  }

  if (req.method !== "POST") return res.status(405).json({ error: "Method not allowed" });

  try {
    const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body || {};
    if (!serverOpenAI && !serverGroq && !serverGemini) {
      return res.status(200).json({
        available: false,
        status: "NOT_CONFIGURED",
        source: "ai_vision_proposal",
        assessment: "UNCERTAIN",
        confidence: 0.0,
        product_identified: false,
        defects: [],
        completeness: "UNKNOWN",
        image_quality: "FAIR",
        reasoning_summary: "ยังไม่ได้ตั้งค่า OPENAI_API_KEY / GROQ_API_KEY / GEMINI_API_KEY ใน Server Environment",
        evidence: [],
        uncertainties: ["AI Vision Judge ยังไม่ได้เชื่อมต่อ API Key ฝั่งเซิร์ฟเวอร์"],
        advisory_summary_th: "",
      });
    }

    const origParsed = stripDataUrlPrefix(body.imageDataUrl);
    if (!origParsed) return res.status(400).json({ error: "INVALID_IMAGE", message: "ไม่พบข้อมูลภาพหลัก" });

    const dataUrls = [body.imageDataUrl];
    const parsedImgs = [origParsed];
    let hasPreprocessed = false;
    if (body.preprocessedImageDataUrl && body.preprocessedImageDataUrl !== body.imageDataUrl) {
      const p = stripDataUrlPrefix(body.preprocessedImageDataUrl);
      if (p) { dataUrls.push(body.preprocessedImageDataUrl); parsedImgs.push(p); hasPreprocessed = true; }
    }
    let refOkCount = 0;
    for (const u of (Array.isArray(body.referenceOkDataUrls) ? body.referenceOkDataUrls.slice(0, 2) : [])) {
      const p = stripDataUrlPrefix(u);
      if (p) { dataUrls.push(u); parsedImgs.push(p); refOkCount++; }
    }
    let refNgCount = 0;
    for (const u of (Array.isArray(body.referenceNgDataUrls) ? body.referenceNgDataUrls.slice(0, 1) : [])) {
      const p = stripDataUrlPrefix(u);
      if (p) { dataUrls.push(u); parsedImgs.push(p); refNgCount++; }
    }

    const promptText = buildJudgePrompt({
      productInfo: body.productInfo || {},
      productStandard: body.productStandard || null,
      defectCriteria: body.defectCriteria || [],
      tolerance: body.tolerance ?? body.productStandard?.tolerance_mm ?? null,
      cameraAngle: body.cameraAngle || "Front",
      criticalZones: body.criticalZones || body.productStandard?.critical_zones || [],
      cvContext: body.cvContext || null,
      refOkCount,
      refNgCount,
      hasPreprocessed,
    });

    const attempts = [];
    if (serverOpenAI) attempts.push(() => runOpenAICompatibleJudge("https://api.openai.com/v1/chat/completions", serverOpenAI, OPENAI_MODEL, "openai", promptText, dataUrls));
    if (serverGroq) attempts.push(() => runOpenAICompatibleJudge("https://api.groq.com/openai/v1/chat/completions", serverGroq, GROQ_MODEL, "groq", promptText, dataUrls));
    if (serverGemini) attempts.push(() => runGeminiJudge(serverGemini, promptText, parsedImgs));

    let lastErr = "No provider available";
    for (const run of attempts) {
      try {
        return res.status(200).json(await run());
      } catch (e) {
        lastErr = e.message || String(e);
      }
    }

    return res.status(200).json({
      available: false,
      status: "ERROR",
      source: "ai_vision_proposal",
      assessment: "UNCERTAIN",
      confidence: 0.0,
      product_identified: false,
      defects: [],
      completeness: "UNKNOWN",
      image_quality: "FAIR",
      reasoning_summary: `AI Vision Judge ไม่สามารถประมวลผลได้: ${lastErr}`,
      evidence: [],
      uncertainties: [lastErr],
      advisory_summary_th: "",
    });
  } catch (err) {
    return res.status(200).json({
      available: false,
      status: "ERROR",
      source: "ai_vision_proposal",
      assessment: "UNCERTAIN",
      confidence: 0.0,
      product_identified: false,
      defects: [],
      completeness: "UNKNOWN",
      image_quality: "FAIR",
      reasoning_summary: `AI Vision Judge Error: ${err.message || "Unknown"}`,
      evidence: [],
      uncertainties: [err.message || "Error"],
      advisory_summary_th: "",
    });
  }
};
