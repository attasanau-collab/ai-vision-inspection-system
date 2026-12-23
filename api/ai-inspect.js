/**
 * Vercel Serverless Function: /api/ai-inspect
 * Performs real Multimodal AI Visual Quality Inspection using Gemini 2.5 Flash Vision.
 *
 * Supports:
 *  - Zero-Shot Auto Inspection (no prior training needed — automatically identifies the product,
 *    locates intact OK zones and defective NOK spots with exact bounding boxes + Thai QC report)
 *  - Few-Shot Reference Grounding (automatically includes the user's trained OK/NG sample images
 *    from Supabase so the AI enforces their exact factory QC criteria)
 *
 * API Key resolution order:
 *  1) Vercel Environment Variable: process.env.GEMINI_API_KEY (recommended for production)
 *  2) Optional key passed from Settings over HTTPS: req.body.geminiApiKey
 */

const GEMINI_MODEL = "gemini-2.5-flash";

function stripDataUrlPrefix(dataUrl) {
  if (!dataUrl || typeof dataUrl !== "string") return null;
  const match = dataUrl.match(/^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/);
  if (!match) return null;
  return { mimeType: match[1], data: match[2] };
}

module.exports = async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");

  if (req.method === "OPTIONS") {
    return res.status(200).end();
  }
  if (req.method === "GET") {
    return res.status(200).json({
      available: true,
      model: GEMINI_MODEL,
      server_key_configured: Boolean((process.env.GEMINI_API_KEY || "").trim()),
    });
  }
  if (req.method !== "POST") {
    return res.status(405).json({ error: "Method not allowed. Use POST." });
  }

  try {
    const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body || {};
    const apiKey = (process.env.GEMINI_API_KEY || body.geminiApiKey || "").trim();

    if (!apiKey) {
      return res.status(400).json({
        error: "GEMINI_API_KEY_MISSING",
        message: "ยังไม่ได้ตั้งค่า Gemini Vision API Key (ตั้งค่าได้ในหน้า Settings หรือ Vercel Environment Variable: GEMINI_API_KEY)",
      });
    }

    const targetImg = stripDataUrlPrefix(body.imageDataUrl);
    if (!targetImg) {
      return res.status(400).json({ error: "INVALID_IMAGE", message: "ไม่พบข้อมูลภาพสำหรับตรวจสอบ" });
    }

    const productInfo = body.productInfo || {};
    const referenceSamples = Array.isArray(body.referenceSamples) ? body.referenceSamples.slice(0, 4) : [];
    const customClasses = Array.isArray(body.defectClasses) && body.defectClasses.length
      ? body.defectClasses
      : ["Scratch", "Crack", "Dent", "Tear", "Stain", "Missing Part", "Surface Defect", "Misalignment", "Deformation", "Print Defect"];

    const parts = [];

    // System / QC Inspector Instructions
    const systemPrompt = `You are a strict, practical Senior Industrial Quality Control (QC) Inspector analyzing real mobile-phone photos of products, parts, or packaging.

CRITICAL RULES:
1. Ignore camera distance (near/far), background surface (floor tiles, table, desk, hand), and mild ambient lighting changes. Focus ONLY on the actual physical product/part being inspected.
2. Inspect the product carefully for real defects: ${customClasses.join(", ")}, tears, rips, crushed corners, dents, cracks, chips, scratches, stains/dirt, burns, rust, missing caps/parts, peeling labels, bad seals, misprints, or deformation.
3. Return accurate normalized bounding boxes in [ymin, xmin, ymax, xmax] format on a 0..1000 integer scale:
   - For EVERY defect found, emit an entry with status_tag: "NOK", exact defect class_name, confidence (0.0 to 1.0), tight box_2d around ONLY the defective spot, and concise Thai detail_th explaining what is wrong.
   - For intact / good parts (or main verified product area when no defect is there), emit at least one entry with status_tag: "OK", class_name: "OK", confidence (0.0 to 1.0), box_2d around the good product/region, and concise Thai detail_th.
4. Verdict rules:
   - "NG": One or more clear physical defects are visible on the product.
   - "OK": Product is clearly visible, in focus, and has NO visible defects.
   - "REVIEW": Image is too blurry, too dark, heavily obscured, does not clearly show a product, or has an uncertain borderline mark that needs human verification.
5. Never invent fake defects on a clean product, and never mark a visibly damaged product as OK. Be honest and precise.`;

    parts.push({ text: systemPrompt });

    // Attach user's trained OK / NG reference photos if available (Few-Shot Grounding!)
    if (referenceSamples.length > 0) {
      parts.push({
        text: "REFERENCE EXAMPLES FROM THIS FACTORY'S QC DATASET (use these to understand what counts as OK vs NG for this specific product):",
      });
      for (const ref of referenceSamples) {
        const parsed = stripDataUrlPrefix(ref.image_data_url);
        if (!parsed) continue;
        const annSummary = Array.isArray(ref.annotations) && ref.annotations.length
          ? ref.annotations.map((a) => `${a.status_tag}:${a.class_name}`).join(", ")
          : ref.sample_type;
        parts.push({ text: `Reference Sample (${ref.sample_type} — labels: ${annSummary}):` });
        parts.push({ inline_data: { mime_type: parsed.mimeType, data: parsed.data } });
      }
    }

    const metaLines = [
      productInfo.product_id ? `Product ID: ${productInfo.product_id}` : null,
      productInfo.product_name ? `Product Name: ${productInfo.product_name}` : null,
      productInfo.part_number ? `Part Number: ${productInfo.part_number}` : null,
      productInfo.material ? `Material: ${productInfo.material}` : null,
    ].filter(Boolean);

    parts.push({
      text: `NOW INSPECT THIS LIVE CAPTURED PRODUCT IMAGE${metaLines.length ? ` (${metaLines.join(" | ")})` : ""}:`,
    });
    parts.push({
      inline_data: { mime_type: targetImg.mimeType, data: targetImg.data },
    });

    const geminiPayload = {
      contents: [{ role: "user", parts }],
      generationConfig: {
        temperature: 0.15,
        responseMimeType: "application/json",
        responseSchema: {
          type: "OBJECT",
          properties: {
            product_detected: { type: "STRING", description: "Short name of the product/part seen in the image (Thai or English)" },
            overall_assessment: { type: "STRING", enum: ["OK", "NG", "REVIEW"] },
            summary_th: { type: "STRING", description: "Clear, practical Thai QC summary explaining why it passed, failed, or needs review" },
            image_quality_ok: { type: "BOOLEAN" },
            detections: {
              type: "ARRAY",
              items: {
                type: "OBJECT",
                properties: {
                  status_tag: { type: "STRING", enum: ["OK", "NOK"] },
                  class_name: { type: "STRING" },
                  confidence: { type: "NUMBER" },
                  box_2d: {
                    type: "ARRAY",
                    items: { type: "INTEGER" },
                    description: "[ymin, xmin, ymax, xmax] scaled 0..1000",
                  },
                  detail_th: { type: "STRING" },
                },
                required: ["status_tag", "class_name", "confidence", "box_2d", "detail_th"],
              },
            },
          },
          required: ["product_detected", "overall_assessment", "summary_th", "image_quality_ok", "detections"],
        },
      },
    };

    const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_MODEL}:generateContent?key=${encodeURIComponent(apiKey)}`;
    const response = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(geminiPayload),
    });

    const rawData = await response.json();
    if (!response.ok) {
      const errMsg = rawData?.error?.message || `Gemini API HTTP ${response.status}`;
      return res.status(response.status).json({ error: "GEMINI_API_ERROR", message: errMsg });
    }

    const text = rawData?.candidates?.[0]?.content?.parts?.[0]?.text;
    if (!text) {
      return res.status(502).json({ error: "EMPTY_AI_RESPONSE", message: "AI Vision ไม่ส่งผลลัพธ์กลับมา" });
    }

    const parsed = JSON.parse(text);
    return res.status(200).json({
      model: GEMINI_MODEL,
      reference_count: referenceSamples.length,
      ...parsed,
    });
  } catch (err) {
    return res.status(500).json({
      error: "AI_INSPECT_EXCEPTION",
      message: err?.message || "เกิดข้อผิดพลาดระหว่างเรียก AI Vision",
    });
  }
};
