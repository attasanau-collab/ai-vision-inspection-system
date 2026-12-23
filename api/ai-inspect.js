/**
 * Vercel Serverless Function: /api/ai-inspect
 * Supports FREE Zero-Training Multimodal AI Visual QC Inspection via:
 *   1) Groq Cloud Vision (meta-llama/llama-4-scout-17b-16e-instruct) — FREE tier for all emails, NO credit card!
 *      Env var: GROQ_API_KEY (or req.body.groqApiKey)
 *   2) Google Gemini Vision (gemini-2.5-flash) — Free on personal Gmail / Paid on Workspace
 *      Env var: GEMINI_API_KEY (or req.body.geminiApiKey)
 *
 * Inspects ONLY the foreground product/object in front of the camera (ignoring floor/table background),
 * returns exact Green (OK) and Red (NOK) bounding boxes + Thai QC explanation.
 */

const GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct";
const GEMINI_MODEL = "gemini-2.5-flash";

function stripDataUrlPrefix(dataUrl) {
  if (!dataUrl || typeof dataUrl !== "string") return null;
  const match = dataUrl.match(/^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/);
  if (!match) return null;
  return { mimeType: match[1], data: match[2] };
}

function buildQCPrompt(productInfo, customClasses) {
  const meta = [
    productInfo.product_id && productInfo.product_id !== "AUTO-QC" ? `Product ID: ${productInfo.product_id}` : null,
    productInfo.product_name ? `Product Name: ${productInfo.product_name}` : null,
    productInfo.material ? `Material: ${productInfo.material}` : null,
  ].filter(Boolean);

  return `You are a practical, strict Industrial Quality Control (QC) Inspector examining a mobile-phone photo of ONE physical product/part/package.

CRITICAL RULES:
1. Focus STRICTLY on the single foreground product in front of the camera. COMPLETELY IGNORE background surfaces (floor tiles, grout lines, table, desk, shadows, light glare, normal printed text/logos, and natural soft folds on flexible pouches).
2. Check ONLY for REAL, unmistakable physical defects on the product: ${customClasses.join(", ")}, tears, rips, holes, cracks, chips, broken caps, severe dents/crushing, heavy stains/dirt, burns, rust, missing parts, or broken seals.
3. Do NOT hallucinate defects on a clean, intact product! If the product looks clean and undamaged, return overall_assessment: "OK" and ONE green "OK" box tightly around the product.
4. Bounding boxes MUST use integer [ymin, xmin, ymax, xmax] normalized 0..1000 strictly inside the product area:
   - status_tag: "OK" -> tight box around intact product/zone
   - status_tag: "NOK" -> tight box ONLY around a real visible defect spot on the product
5. Return ONLY valid JSON with this exact shape:
{
  "product_detected": "short product name in Thai or English",
  "overall_assessment": "OK" | "NG" | "REVIEW",
  "summary_th": "concise Thai QC summary",
  "image_quality_ok": true,
  "detections": [
    {
      "status_tag": "OK" | "NOK",
      "class_name": "OK" | "Scratch" | "Crack" | "Dent" | "Tear" | "Stain" | "Missing Part" | "Surface Defect" | "Deformation",
      "confidence": 0.92,
      "box_2d": [150, 200, 850, 780],
      "detail_th": "short Thai explanation"
    }
  ]
}
${meta.length ? `Product context: ${meta.join(" | ")}` : ""}`;
}

async function inspectWithGroq(apiKey, dataUrl, productInfo, customClasses) {
  const prompt = buildQCPrompt(productInfo, customClasses);
  const r = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: GROQ_MODEL,
      temperature: 0.1,
      response_format: { type: "json_object" },
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: prompt },
            { type: "image_url", image_url: { url: dataUrl } },
          ],
        },
      ],
    }),
  });
  const data = await r.json();
  if (!r.ok) {
    throw new Error(data?.error?.message || `Groq API HTTP ${r.status}`);
  }
  const text = data?.choices?.[0]?.message?.content;
  if (!text) throw new Error("Empty Groq Vision response");
  return { model: GROQ_MODEL, provider: "groq", ...JSON.parse(text) };
}

async function inspectWithGemini(apiKey, targetImg, productInfo, customClasses, referenceSamples) {
  const parts = [{ text: buildQCPrompt(productInfo, customClasses) }];
  for (const ref of referenceSamples.slice(0, 3)) {
    const parsed = stripDataUrlPrefix(ref.image_data_url);
    if (!parsed) continue;
    parts.push({ text: `Factory reference sample (${ref.sample_type}):` });
    parts.push({ inline_data: { mime_type: parsed.mimeType, data: parsed.data } });
  }
  parts.push({ text: "Now inspect this live product image:" });
  parts.push({ inline_data: { mime_type: targetImg.mimeType, data: targetImg.data } });

  const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_MODEL}:generateContent?key=${encodeURIComponent(apiKey)}`;
  const r = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      contents: [{ role: "user", parts }],
      generationConfig: { temperature: 0.15, responseMimeType: "application/json" },
    }),
  });
  const data = await r.json();
  if (!r.ok) {
    const err = new Error(data?.error?.message || `Gemini API HTTP ${r.status}`);
    err.statusCode = r.status;
    throw err;
  }
  const text = data?.candidates?.[0]?.content?.parts?.[0]?.text;
  if (!text) throw new Error("Empty Gemini Vision response");
  return { model: GEMINI_MODEL, provider: "gemini", ...JSON.parse(text) };
}

module.exports = async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");

  if (req.method === "OPTIONS") return res.status(200).end();

  const serverGroq = (process.env.GROQ_API_KEY || "").trim();
  const serverGemini = (process.env.GEMINI_API_KEY || "").trim();

  if (req.method === "GET") {
    return res.status(200).json({
      available: true,
      groq_configured: Boolean(serverGroq),
      gemini_configured: Boolean(serverGemini),
      server_key_configured: Boolean(serverGroq || serverGemini),
      model: serverGroq ? GROQ_MODEL : GEMINI_MODEL,
    });
  }

  if (req.method !== "POST") {
    return res.status(405).json({ error: "Method not allowed" });
  }

  try {
    const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body || {};
    const groqKey = (serverGroq || body.groqApiKey || "").trim();
    const geminiKey = (serverGemini || body.geminiApiKey || "").trim();

    if (!groqKey && !geminiKey) {
      return res.status(400).json({
        error: "AI_KEY_MISSING",
        message: "ยังไม่ได้ตั้งค่า GROQ_API_KEY (ฟรี) หรือ GEMINI_API_KEY",
      });
    }

    const targetImg = stripDataUrlPrefix(body.imageDataUrl);
    if (!targetImg) {
      return res.status(400).json({ error: "INVALID_IMAGE", message: "ไม่พบข้อมูลภาพ" });
    }

    const productInfo = body.productInfo || {};
    const customClasses = Array.isArray(body.defectClasses) && body.defectClasses.length
      ? body.defectClasses
      : ["Scratch", "Crack", "Dent", "Tear", "Stain", "Missing Part", "Surface Defect", "Deformation"];
    const referenceSamples = Array.isArray(body.referenceSamples) ? body.referenceSamples : [];

    // Prefer Groq Vision (Free tier works on ALL accounts including School emails!)
    if (groqKey) {
      try {
        const result = await inspectWithGroq(groqKey, body.imageDataUrl, productInfo, customClasses);
        return res.status(200).json(result);
      } catch (groqErr) {
        if (!geminiKey) {
          return res.status(502).json({ error: "GROQ_API_ERROR", message: groqErr.message });
        }
      }
    }

    // Fallback to Gemini Vision
    const result = await inspectWithGemini(geminiKey, targetImg, productInfo, customClasses, referenceSamples);
    return res.status(200).json(result);
  } catch (err) {
    return res.status(err.statusCode || 500).json({
      error: "AI_INSPECT_ERROR",
      message: err.message || "เกิดข้อผิดพลาดระหว่างเรียก AI Vision",
    });
  }
};
