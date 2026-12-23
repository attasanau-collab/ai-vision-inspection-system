/**
 * Vercel Serverless Function: /api/ai-inspect
 * STRICT ROLE: Advisory Explanation Assistant ONLY (NOT the primary QA decision maker!).
 *
 * Uses Groq (Llama 4 Scout) or Gemini (2.5 Flash) to provide human-readable Thai visual
 * observations and supplementary context for the QC operator.
 * Does NOT decide OK/NG and does NOT fabricate YOLO bounding boxes.
 */

const GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct";
const GEMINI_MODEL = "gemini-2.5-flash";

function stripDataUrlPrefix(dataUrl) {
  if (!dataUrl || typeof dataUrl !== "string") return null;
  const match = dataUrl.match(/^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/);
  if (!match) return null;
  return { mimeType: match[1], data: match[2] };
}

function buildAdvisoryPrompt(productInfo, cvContext) {
  const meta = [
    productInfo.product_id ? `Product ID: ${productInfo.product_id}` : null,
    productInfo.product_name ? `Product Name: ${productInfo.product_name}` : null,
    cvContext?.decision ? `Primary CV Decision: ${cvContext.decision}` : null,
    cvContext?.score != null ? `CV Score: ${cvContext.score} / Threshold: ${cvContext.threshold}` : null,
  ].filter(Boolean);

  return `You are a Quality Control Advisory Assistant providing supplementary visual observations in Thai for a human QC inspector.
IMPORTANT: You are NOT making the final OK/NG decision (the primary YOLO/PatchCore CV model handles formal grading).
Describe clearly and concisely:
1) What physical product/part is visible in the foreground (ignoring floor tiles/tables).
2) Any visible surface remarks, lighting/focus observations, or potential areas the human inspector should double-check.
Return ONLY valid JSON:
{
  "product_detected": "short product name",
  "advisory_summary_th": "concise Thai observation (2-3 sentences max)",
  "visual_notes": ["short bullet note 1 in Thai", "short bullet note 2 in Thai"]
}
${meta.length ? `Context: ${meta.join(" | ")}` : ""}`;
}

async function runGroqAdvisory(apiKey, dataUrl, productInfo, cvContext) {
  const r = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: GROQ_MODEL,
      temperature: 0.2,
      response_format: { type: "json_object" },
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: buildAdvisoryPrompt(productInfo, cvContext) },
            { type: "image_url", image_url: { url: dataUrl } },
          ],
        },
      ],
    }),
  });
  const data = await r.json();
  if (!r.ok) throw new Error(data?.error?.message || `Groq HTTP ${r.status}`);
  const text = data?.choices?.[0]?.message?.content;
  if (!text) throw new Error("Empty Groq advisory response");
  return { role: "advisory_assistant", is_decision_maker: false, provider: "groq", model: GROQ_MODEL, ...JSON.parse(text) };
}

async function runGeminiAdvisory(apiKey, targetImg, productInfo, cvContext) {
  const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_MODEL}:generateContent?key=${encodeURIComponent(apiKey)}`;
  const r = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      contents: [
        {
          role: "user",
          parts: [
            { text: buildAdvisoryPrompt(productInfo, cvContext) },
            { inline_data: { mime_type: targetImg.mimeType, data: targetImg.data } },
          ],
        },
      ],
      generationConfig: { temperature: 0.2, responseMimeType: "application/json" },
    }),
  });
  const data = await r.json();
  if (!r.ok) {
    const err = new Error(data?.error?.message || `Gemini HTTP ${r.status}`);
    err.statusCode = r.status;
    throw err;
  }
  const text = data?.candidates?.[0]?.content?.parts?.[0]?.text;
  if (!text) throw new Error("Empty Gemini advisory response");
  return { role: "advisory_assistant", is_decision_maker: false, provider: "gemini", model: GEMINI_MODEL, ...JSON.parse(text) };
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
      role: "advisory_assistant",
      is_decision_maker: false,
      groq_configured: Boolean(serverGroq),
      gemini_configured: Boolean(serverGemini),
      server_key_configured: Boolean(serverGroq || serverGemini),
      model: serverGroq ? GROQ_MODEL : GEMINI_MODEL,
    });
  }

  if (req.method !== "POST") return res.status(405).json({ error: "Method not allowed" });

  try {
    const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body || {};
    const groqKey = (serverGroq || body.groqApiKey || "").trim();
    const geminiKey = (serverGemini || body.geminiApiKey || "").trim();

    if (!groqKey && !geminiKey) {
      return res.status(400).json({
        error: "ADVISORY_KEY_MISSING",
        message: "ยังไม่ได้ตั้งค่า Advisory AI Key (Groq หรือ Gemini)",
      });
    }

    const targetImg = stripDataUrlPrefix(body.imageDataUrl);
    if (!targetImg) return res.status(400).json({ error: "INVALID_IMAGE", message: "ไม่พบข้อมูลภาพ" });

    const productInfo = body.productInfo || {};
    const cvContext = body.cvContext || {};

    if (groqKey) {
      try {
        return res.status(200).json(await runGroqAdvisory(groqKey, body.imageDataUrl, productInfo, cvContext));
      } catch (e) {
        if (!geminiKey) return res.status(502).json({ error: "GROQ_ERROR", message: e.message });
      }
    }

    return res.status(200).json(await runGeminiAdvisory(geminiKey, targetImg, productInfo, cvContext));
  } catch (err) {
    return res.status(err.statusCode || 500).json({
      error: "ADVISORY_ERROR",
      message: err.message || "Advisory AI unavailable",
    });
  }
};
