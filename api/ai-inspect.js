/**
 * Vercel Serverless Function: /api/ai-inspect
 * Dual-Role Vision Endpoint (Server-Side API Keys ONLY — never exposed to Frontend):
 *   1) AI Vision Judge (Model B): Inspects Original + Preprocessed + Reference OK/NG images
 *      with Product Standard, Defect Criteria & Tolerance -> returns strict Structured JSON:
 *      { assessment: "OK"|"NOK"|"UNCERTAIN", confidence, product_identified, defects[],
 *        completeness, image_quality, reasoning_summary, evidence[], uncertainties[] }
 *   2) AI Advisory: Concise Thai human-readable explanation for QC operators (supplementary).
 *
 * Verified Vision Models:
 *   - Groq: meta-llama/llama-4-scout-17b-16e-instruct (multi-image vision + JSON object mode)
 *   - Gemini: gemini-2.5-flash (multi-image vision + JSON mime type)
 */

const GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct";
const GEMINI_MODEL = "gemini-2.5-flash";

function stripDataUrlPrefix(dataUrl) {
  if (!dataUrl || typeof dataUrl !== "string") return null;
  const match = dataUrl.match(/^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/);
  if (!match) return null;
  return { mimeType: match[1], data: match[2] };
}

function buildJudgePrompt({ productInfo, productStandard, defectCriteria, tolerance, cvContext, refOkCount, refNgCount, hasPreprocessed }) {
  const infoLines = [
    productInfo?.product_id ? `Product ID: ${productInfo.product_id}` : "Product ID: (not specified)",
    productInfo?.product_name ? `Product Name: ${productInfo.product_name}` : null,
    productInfo?.part_number ? `Part Number: ${productInfo.part_number}` : null,
    productInfo?.material ? `Material: ${productInfo.material}` : null,
    productStandard?.standard_width_mm ? `Standard Size: ${productStandard.standard_width_mm} x ${productStandard.standard_height_mm || "?"} mm` : null,
    tolerance != null ? `Tolerance: +/- ${tolerance} mm` : null,
    productStandard?.notes ? `QA Notes: ${productStandard.notes}` : null,
    Array.isArray(defectCriteria) && defectCriteria.length ? `Defect Criteria: ${defectCriteria.join(", ")}` : "Defect Criteria: Scratch, Crack, Tear, Dent, Missing Part, Surface Defect, Misalignment",
  ].filter(Boolean);

  const imageMap = ["Image 1: Original Inspection Image (target part to inspect)."];
  let idx = 2;
  if (hasPreprocessed) {
    imageMap.push(`Image ${idx++}: Preprocessed / Foreground-Isolated Crop of the target part.`);
  }
  for (let i = 0; i < refOkCount; i++) {
    imageMap.push(`Image ${idx++}: Reference OK Image #${i + 1} (known GOOD standard part).`);
  }
  for (let i = 0; i < refNgCount; i++) {
    imageMap.push(`Image ${idx++}: Reference NG Image #${i + 1} (known DEFECTIVE example).`);
  }

  const cvHint = cvContext
    ? `Auxiliary CV Metrics (for cross-check only — judge strictly from what you actually SEE in the images): OpenCV Sharpness=${cvContext.sharpness ?? "n/a"}, Brightness=${cvContext.brightness ?? "n/a"}, PatchCore Raw Distance=${cvContext.score ?? "n/a"} vs Threshold=${cvContext.threshold ?? "n/a"}.`
    : "";

  return `You are a Senior Industrial Quality Control AI Vision Judge.
Carefully inspect the target part in Image 1 (and its preprocessed crop if provided), comparing against any Reference OK / NG images while IGNORING background surfaces (tables, floor tiles, hands, shadows).

PRODUCT CONTEXT:
${infoLines.join("\n")}

ATTACHED IMAGES:
${imageMap.join("\n")}

${cvHint}

EVALUATE ALL 10 QUESTIONS BASED STRICTLY ON VISUAL EVIDENCE:
1. What type of product/part is shown?
2. Is the part physically complete (full intact part vs cut/torn/half-missing)?
3. Are any parts/sections missing?
4. Are there visible cracks?
5. Are there visible tears/rips?
6. Are there visible scratches?
7. Is the shape or proportion visibly abnormal compared to Reference OK?
8. Are there any other clearly visible defects?
9. Is image quality sufficient for reliable inspection (not severely blurry/dark/occluded)?
10. Overall assessment: "OK", "NOK", or "UNCERTAIN".

STRICT ANTI-HALLUCINATION RULES:
- NEVER invent or guess defects that are not clearly visible in the image.
- Minor lighting differences, slight camera angle shifts, or background clutter are NOT defects -> do NOT mark NOK for lighting/background alone!
- If the image is blurry, too dark, occluded, or you cannot verify clearly, set "assessment": "UNCERTAIN", "confidence": 0.0, "image_quality": "POOR", and list reasons in "uncertainties".
- Only set "assessment": "NOK" when you have concrete visual evidence of a real defect or incomplete/missing part, and describe the exact location in "defects" and "evidence".
- Write "reasoning_summary", "defects[].description", "defects[].location_description", "evidence", "uncertainties", and "advisory_summary_th" in concise, professional Thai.

Return ONLY valid JSON matching this EXACT schema:
{
  "assessment": "OK" | "NOK" | "UNCERTAIN",
  "confidence": 0.0,
  "product_identified": true | false,
  "product_type": "short product description in Thai",
  "defects": [
    {
      "type": "SCRATCH | CRACK | TEAR | DENT | MISSING_PART | INCOMPLETE | SURFACE_DEFECT | MISALIGNMENT",
      "severity": "LOW | MEDIUM | HIGH",
      "description": "คำอธิบายตำหนิภาษาไทย",
      "location_description": "ตำแหน่งบนชิ้นงาน"
    }
  ],
  "completeness": "COMPLETE" | "INCOMPLETE" | "UNKNOWN",
  "image_quality": "GOOD" | "FAIR" | "POOR",
  "reasoning_summary": "สรุปเหตุผลการประเมินภาษาไทยอย่างกระชับ",
  "evidence": ["หลักฐานที่มองเห็นจริงในภาพ"],
  "uncertainties": ["ข้อจำกัดหรือจุดที่ไม่แน่ใจ (ว่างไว้ [] หากชัดเจน)"],
  "advisory_summary_th": "คำอธิบายและคำแนะนำเพิ่มเติมสำหรับผู้ตรวจสอบ QC หน้างาน 1-2 ประโยค"
}`;
}

function sanitizeJudgeResult(raw, provider, modelName) {
  const validAssessments = new Set(["OK", "NOK", "UNCERTAIN"]);
  const validComplete = new Set(["COMPLETE", "INCOMPLETE", "UNKNOWN"]);
  const validQuality = new Set(["GOOD", "FAIR", "POOR"]);

  let assessment = String(raw?.assessment || "UNCERTAIN").trim().toUpperCase();
  if (assessment === "NG") assessment = "NOK";
  if (!validAssessments.has(assessment)) assessment = "UNCERTAIN";

  let confidence = Number(raw?.confidence);
  if (!Number.isFinite(confidence)) confidence = 0;
  confidence = Number(Math.max(0, Math.min(1, confidence)).toFixed(4));

  let completeness = String(raw?.completeness || "UNKNOWN").trim().toUpperCase();
  if (!validComplete.has(completeness)) completeness = "UNKNOWN";

  let image_quality = String(raw?.image_quality || "FAIR").trim().toUpperCase();
  if (!validQuality.has(image_quality)) image_quality = "FAIR";

  const defects = Array.isArray(raw?.defects)
    ? raw.defects
        .filter((d) => d && (d.type || d.description))
        .map((d) => ({
          type: String(d.type || "SURFACE_DEFECT").trim().toUpperCase(),
          severity: ["LOW", "MEDIUM", "HIGH"].includes(String(d.severity || "").toUpperCase())
            ? String(d.severity).toUpperCase()
            : "MEDIUM",
          description: String(d.description || "").trim(),
          location_description: String(d.location_description || "บนตัวชิ้นงาน").trim(),
        }))
    : [];

  const evidence = Array.isArray(raw?.evidence) ? raw.evidence.map((e) => String(e).trim()).filter(Boolean) : [];
  const uncertainties = Array.isArray(raw?.uncertainties) ? raw.uncertainties.map((u) => String(u).trim()).filter(Boolean) : [];

  // Anti-hallucination guardrail: NOK without defect AND without incomplete completeness -> downgrade to UNCERTAIN
  if (assessment === "NOK" && defects.length === 0 && completeness !== "INCOMPLETE") {
    assessment = "UNCERTAIN";
    uncertainties.push("AI Vision ระบุ NOK แต่ไม่ได้ระบุหลักฐานตำหนิชัดเจน");
  }
  if (image_quality === "POOR" && assessment === "OK") {
    assessment = "UNCERTAIN";
    confidence = Math.min(confidence, 0.4);
    uncertainties.push("คุณภาพภาพต่ำ (POOR) ไม่เพียงพอสำหรับยืนยัน OK");
  }
  if (assessment === "UNCERTAIN") {
    confidence = Math.min(confidence, 0.5);
  }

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
    is_decision_maker: false, // Final decision ALWAYS belongs to Unified Decision Engine
  };
}

async function runGroqJudge(apiKey, promptText, imageDataUrls) {
  const content = [{ type: "text", text: promptText }];
  for (const url of imageDataUrls) {
    content.push({ type: "image_url", image_url: { url } });
  }
  const r = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: GROQ_MODEL,
      temperature: 0.1,
      max_tokens: 900,
      response_format: { type: "json_object" },
      messages: [{ role: "user", content }],
    }),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(data?.error?.message || `Groq HTTP ${r.status}`);
  const text = data?.choices?.[0]?.message?.content;
  if (!text) throw new Error("Empty Groq Vision Judge response");
  return sanitizeJudgeResult(JSON.parse(text), "groq", GROQ_MODEL);
}

async function runGeminiJudge(apiKey, promptText, parsedImages) {
  const parts = [{ text: promptText }];
  for (const img of parsedImages) {
    parts.push({ inline_data: { mime_type: img.mimeType, data: img.data } });
  }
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
  if (!r.ok) {
    const err = new Error(data?.error?.message || `Gemini HTTP ${r.status}`);
    err.statusCode = r.status;
    throw err;
  }
  const text = data?.candidates?.[0]?.content?.parts?.[0]?.text;
  if (!text) throw new Error("Empty Gemini Vision Judge response");
  return sanitizeJudgeResult(JSON.parse(text), "gemini", GEMINI_MODEL);
}

module.exports = async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");

  if (req.method === "OPTIONS") return res.status(200).end();

  // API keys strictly live in Server Environment ONLY (never exposed to frontend)
  const serverGroq = (process.env.GROQ_API_KEY || "").trim();
  const serverGemini = (process.env.GEMINI_API_KEY || "").trim();

  if (req.method === "GET") {
    return res.status(200).json({
      available: true,
      role: "ai_vision_judge_and_advisory",
      is_decision_maker: false,
      groq_configured: Boolean(serverGroq),
      gemini_configured: Boolean(serverGemini),
      server_key_configured: Boolean(serverGroq || serverGemini),
      model: serverGroq ? GROQ_MODEL : serverGemini ? GEMINI_MODEL : "NOT_CONFIGURED",
    });
  }

  if (req.method !== "POST") return res.status(405).json({ error: "Method not allowed" });

  try {
    const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body || {};
    if (!serverGroq && !serverGemini) {
      return res.status(200).json({
        available: false,
        status: "NOT_CONFIGURED",
        assessment: "UNCERTAIN",
        confidence: 0.0,
        product_identified: false,
        defects: [],
        completeness: "UNKNOWN",
        image_quality: "FAIR",
        reasoning_summary: "ยังไม่ได้ตั้งค่า GROQ_API_KEY หรือ GEMINI_API_KEY ใน Server Environment",
        evidence: [],
        uncertainties: ["AI Vision Judge ยังไม่ได้เชื่อมต่อ API Key ฝั่งเซิร์ฟเวอร์"],
        advisory_summary_th: "",
      });
    }

    const origParsed = stripDataUrlPrefix(body.imageDataUrl);
    if (!origParsed) return res.status(400).json({ error: "INVALID_IMAGE", message: "ไม่พบข้อมูลภาพหลัก" });

    // Collect ordered multi-image inputs: Original + Preprocessed + Reference OK (max 2) + Reference NG (max 1)
    const dataUrls = [body.imageDataUrl];
    const parsedImgs = [origParsed];

    let hasPreprocessed = false;
    if (body.preprocessedImageDataUrl && body.preprocessedImageDataUrl !== body.imageDataUrl) {
      const p = stripDataUrlPrefix(body.preprocessedImageDataUrl);
      if (p) {
        dataUrls.push(body.preprocessedImageDataUrl);
        parsedImgs.push(p);
        hasPreprocessed = true;
      }
    }

    const refOkList = Array.isArray(body.referenceOkDataUrls) ? body.referenceOkDataUrls.slice(0, 2) : [];
    let refOkCount = 0;
    for (const u of refOkList) {
      const p = stripDataUrlPrefix(u);
      if (p) {
        dataUrls.push(u);
        parsedImgs.push(p);
        refOkCount++;
      }
    }

    const refNgList = Array.isArray(body.referenceNgDataUrls) ? body.referenceNgDataUrls.slice(0, 1) : [];
    let refNgCount = 0;
    for (const u of refNgList) {
      const p = stripDataUrlPrefix(u);
      if (p) {
        dataUrls.push(u);
        parsedImgs.push(p);
        refNgCount++;
      }
    }

    const promptText = buildJudgePrompt({
      productInfo: body.productInfo || {},
      productStandard: body.productStandard || null,
      defectCriteria: body.defectCriteria || [],
      tolerance: body.tolerance ?? body.productStandard?.tolerance_mm ?? null,
      cvContext: body.cvContext || null,
      refOkCount,
      refNgCount,
      hasPreprocessed,
    });

    if (serverGroq) {
      try {
        return res.status(200).json(await runGroqJudge(serverGroq, promptText, dataUrls));
      } catch (e) {
        if (!serverGemini) {
          return res.status(200).json({
            available: false,
            status: "ERROR",
            provider: "groq",
            model: GROQ_MODEL,
            assessment: "UNCERTAIN",
            confidence: 0.0,
            product_identified: false,
            defects: [],
            completeness: "UNKNOWN",
            image_quality: "FAIR",
            reasoning_summary: `AI Vision Judge (Groq) ขัดข้องชั่วคราว: ${e.message}`,
            evidence: [],
            uncertainties: [`Groq API error: ${e.message}`],
            advisory_summary_th: "",
          });
        }
      }
    }

    return res.status(200).json(await runGeminiJudge(serverGemini, promptText, parsedImgs));
  } catch (err) {
    return res.status(200).json({
      available: false,
      status: "ERROR",
      assessment: "UNCERTAIN",
      confidence: 0.0,
      product_identified: false,
      defects: [],
      completeness: "UNKNOWN",
      image_quality: "FAIR",
      reasoning_summary: `AI Vision Judge ไม่สามารถประมวลผลได้: ${err.message || "Unknown error"}`,
      evidence: [],
      uncertainties: [err.message || "Vision API unavailable"],
      advisory_summary_th: "",
    });
  }
};
