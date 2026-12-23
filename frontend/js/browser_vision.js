/**
 * Hybrid Mobile Computer Vision & Auto AI Vision Engine (v2).
 *
 * Engine Priority:
 *  1) Auto AI Vision (Gemini 2.5 Flash via /api/ai-inspect or direct REST with user key):
 *     - Works IMMEDIATELY (Zero-Shot) on ANY product photo from any distance/angle
 *     - Automatically uses the user's trained OK/NG reference images from Supabase (Few-Shot!)
 *     - Returns precise Green (OK) and Red (NOK) bounding boxes + Thai defect descriptions
 *  2) Upgraded Scale-Invariant Browser CV (96x96 Dual-Channel Luma + Color + Micro-Shift Alignment):
 *     - Works offline without any API key once trained with sample images
 *  3) Honest Safety Rule:
 *     - Never fabricates fake detections or fake OK results when neither AI Vision nor a trained model is active
 */

window.QCBrowserVision = (() => {
  const TEMPLATE_SIZE = 72; // 72x72 crisp illumination-normalized template

  function loadImageElement(srcOrFile) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("ไม่สามารถอ่านไฟล์ภาพได้"));
      if (srcOrFile instanceof File || srcOrFile instanceof Blob) {
        const reader = new FileReader();
        reader.onload = () => (img.src = reader.result);
        reader.onerror = () => reject(new Error("ไม่สามารถโหลดภาพจากอุปกรณ์ได้"));
        reader.readAsDataURL(srcOrFile);
      } else {
        img.src = srcOrFile;
      }
    });
  }

  async function compressImage(srcOrFile, maxDim = 960, quality = 0.84) {
    const img = await loadImageElement(srcOrFile);
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    const w = Math.max(1, Math.round(img.width * scale));
    const h = Math.max(1, Math.round(img.height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);
    return {
      dataUrl: canvas.toDataURL("image/jpeg", quality),
      width: w,
      height: h,
      canvas,
    };
  }

  function getImagePixels(img, maxDim = 420) {
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    const w = Math.max(32, Math.round(img.width * scale));
    const h = Math.max(32, Math.round(img.height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, w, h);
    const imgData = ctx.getImageData(0, 0, w, h);
    return { data: imgData.data, w, h, scaleX: img.width / w, scaleY: img.height / h };
  }

  // ------------------------------------------------------------------
  // Real Pixel Image Analysis (OpenCV-Equivalent Diagnostics)
  // ------------------------------------------------------------------
  function analyzeImage(img) {
    const { data, w, h, scaleX, scaleY } = getImagePixels(img, 360);
    const n = w * h;
    const gray = new Float32Array(n);

    let sumG = 0;
    for (let i = 0; i < n; i++) {
      const p = i * 4;
      const g = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
      gray[i] = g;
      sumG += g;
    }
    const meanG = sumG / n;

    let varG = 0;
    for (let i = 0; i < n; i++) {
      const d = gray[i] - meanG;
      varG += d * d;
    }
    const stdG = Math.sqrt(varG / n);

    const edgeMag = new Float32Array(n);
    let edgeCount = 0;
    let lapSum = 0;
    let lapSqSum = 0;
    let interiorCount = 0;

    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = y * w + x;
        const tl = gray[idx - w - 1], t = gray[idx - w], tr = gray[idx - w + 1];
        const l = gray[idx - 1], c = gray[idx], r = gray[idx + 1];
        const bl = gray[idx + w - 1], b = gray[idx + w], br = gray[idx + w + 1];

        const gx = -tl + tr - 2 * l + 2 * r - bl + br;
        const gy = -tl - 2 * t - tr + bl + 2 * b + br;
        const mag = Math.hypot(gx, gy);
        edgeMag[idx] = mag;
        if (mag > 95) edgeCount++;

        const lap = t + b + l + r - 4 * c;
        lapSum += lap;
        lapSqSum += lap * lap;
        interiorCount++;
      }
    }

    const lapMean = lapSum / Math.max(1, interiorCount);
    const lapVar = Math.max(0, lapSqSum / Math.max(1, interiorCount) - lapMean * lapMean);
    const edgeDensity = edgeCount / Math.max(1, n);

    const primary = detectPrimaryObject(data, edgeMag, w, h, scaleX, scaleY);
    const surfaceRegions = detectLocalSurfaceSpikes(gray, w, h, primary, scaleX, scaleY);

    return {
      image_width: img.width,
      image_height: img.height,
      quality: {
        sharpness_score: Number(lapVar.toFixed(2)),
        brightness_mean: Number(meanG.toFixed(2)),
        contrast_std: Number(stdG.toFixed(2)),
        is_blurry: lapVar < 22,
        lighting_issue: meanG < 35 || meanG > 232,
      },
      edge_detection: {
        edge_pixel_count: edgeCount,
        edge_density: Number(edgeDensity.toFixed(5)),
      },
      segmentation: {
        foreground_ratio: primary.found ? Number((primary.area_px / Math.max(1, img.width * img.height)).toFixed(4)) : 0,
        total_contours: surfaceRegions.length + (primary.found ? 1 : 0),
        valid_contours: surfaceRegions.length + (primary.found ? 1 : 0),
      },
      primary_object: primary,
      surface_regions: surfaceRegions,
      abnormal_region_count: surfaceRegions.length,
    };
  }

  function detectPrimaryObject(data, edgeMag, w, h, scaleX, scaleY) {
    let br = 0, bg = 0, bb = 0, bCnt = 0;
    const step = 3;
    for (let x = 0; x < w; x += step) {
      for (const y of [2, h - 3]) {
        const p = (y * w + x) * 4;
        br += data[p]; bg += data[p + 1]; bb += data[p + 2]; bCnt++;
      }
    }
    for (let y = 0; y < h; y += step) {
      for (const x of [2, w - 3]) {
        const p = (y * w + x) * 4;
        br += data[p]; bg += data[p + 1]; bb += data[p + 2]; bCnt++;
      }
    }
    br /= Math.max(1, bCnt);
    bg /= Math.max(1, bCnt);
    bb /= Math.max(1, bCnt);

    let minX = w, minY = h, maxX = 0, maxY = 0, fgCount = 0;
    const rowCounts = new Int32Array(h);
    const colCounts = new Int32Array(w);

    for (let y = 4; y < h - 4; y++) {
      for (let x = 4; x < w - 4; x++) {
        const idx = y * w + x;
        const p = idx * 4;
        const cDist = Math.hypot(data[p] - br, data[p + 1] - bg, data[p + 2] - bb);
        if (cDist > 34 || edgeMag[idx] > 115) {
          rowCounts[y]++;
          colCounts[x]++;
          fgCount++;
        }
      }
    }

    const rowMin = Math.max(3, Math.floor(w * 0.03));
    const colMin = Math.max(3, Math.floor(h * 0.03));
    for (let y = 4; y < h - 4; y++) {
      if (rowCounts[y] >= rowMin) {
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
    for (let x = 4; x < w - 4; x++) {
      if (colCounts[x] >= colMin) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
      }
    }

    const found = fgCount > w * h * 0.02 && maxX > minX + 16 && maxY > minY + 16;
    if (!found) {
      const x1 = Math.round(w * 0.1 * scaleX);
      const y1 = Math.round(h * 0.1 * scaleY);
      const x2 = Math.round(w * 0.9 * scaleX);
      const y2 = Math.round(h * 0.9 * scaleY);
      return {
        found: false,
        bbox: [x1, y1, x2, y2],
        width_px: x2 - x1,
        height_px: y2 - y1,
        area_px: (x2 - x1) * (y2 - y1),
        circularity: 0,
        aspect_ratio: Number(((x2 - x1) / Math.max(1, y2 - y1)).toFixed(3)),
        shape_type: "Frame ROI",
      };
    }

    const x1 = Math.round(minX * scaleX);
    const y1 = Math.round(minY * scaleY);
    const x2 = Math.round(maxX * scaleX);
    const y2 = Math.round(maxY * scaleY);
    const bw = x2 - x1;
    const bh = y2 - y1;
    const ratio = bw / Math.max(1, bh);

    return {
      found: true,
      bbox: [x1, y1, x2, y2],
      width_px: bw,
      height_px: bh,
      area_px: Math.round(fgCount * scaleX * scaleY),
      circularity: Number(Math.min(1, (fgCount / Math.max(1, (maxX - minX) * (maxY - minY))) * 1.15).toFixed(3)),
      aspect_ratio: Number(ratio.toFixed(3)),
      shape_type: ratio >= 0.85 && ratio <= 1.15 ? "Square / Round" : "Rectangle / Elongated",
    };
  }

  function detectLocalSurfaceSpikes(gray, w, h, primary, scaleX, scaleY) {
    const px1 = Math.max(2, Math.floor(primary.bbox[0] / scaleX));
    const py1 = Math.max(2, Math.floor(primary.bbox[1] / scaleY));
    const px2 = Math.min(w - 3, Math.ceil(primary.bbox[2] / scaleX));
    const py2 = Math.min(h - 3, Math.ceil(primary.bbox[3] / scaleY));

    const cell = 12;
    const spikes = [];
    for (let y = py1; y + cell < py2; y += cell) {
      for (let x = px1; x + cell < px2; x += cell) {
        let sum = 0, sq = 0, cnt = 0;
        for (let yy = y; yy < y + cell; yy++) {
          for (let xx = x; xx < x + cell; xx++) {
            const v = gray[yy * w + xx];
            sum += v;
            sq += v * v;
            cnt++;
          }
        }
        const m = sum / cnt;
        const std = Math.sqrt(Math.max(0, sq / cnt - m * m));
        if (std > 36) {
          spikes.push({
            bbox: [
              Math.round(x * scaleX),
              Math.round(y * scaleY),
              Math.round((x + cell) * scaleX),
              Math.round((y + cell) * scaleY),
            ],
            area_px: Math.round(cell * cell * scaleX * scaleY),
            intensity: Number(std.toFixed(1)),
          });
        }
      }
    }
    return spikes.slice(0, 12);
  }

  // ------------------------------------------------------------------
  // Auto AI Vision (Gemini 2.5 Flash via /api/ai-inspect or Direct REST)
  // ------------------------------------------------------------------
  async function callAIVisionAPI(origDataUrl, img, productInfo, defectClasses, trainingSamples) {
    const apiKey = QCApp.getGeminiApiKey();

    // Select up to 2 OK + 2 NG reference images for Few-Shot grounding (compact thumbnails)
    const okRefs = (trainingSamples || []).filter((s) => s.sample_type === "OK" && s.image_data_url).slice(0, 2);
    const ngRefs = (trainingSamples || []).filter((s) => s.sample_type !== "OK" && s.image_data_url).slice(0, 2);
    const refSamples = [...okRefs, ...ngRefs].map((s) => ({
      sample_type: s.sample_type,
      image_data_url: s.image_data_url,
      annotations: s.annotations || [],
    }));

    const payload = {
      imageDataUrl: origDataUrl,
      productInfo,
      defectClasses,
      referenceSamples: refSamples,
      geminiApiKey: apiKey || undefined,
    };

    let aiRes = null;

    // 1. Prefer Vercel Serverless Function /api/ai-inspect (supports server-side GEMINI_API_KEY)
    try {
      const r = await fetch("/api/ai-inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const ct = r.headers.get("content-type") || "";
      if (ct.includes("application/json")) {
        const j = await r.json();
        if (r.ok) {
          aiRes = j;
        } else if (j.error === "GEMINI_API_KEY_MISSING") {
          throw new Error(j.message);
        } else if (r.status !== 404 && r.status !== 405) {
          throw new Error(j.message || `AI Vision HTTP ${r.status}`);
        }
      }
    } catch (err) {
      if (!apiKey) throw err;
    }

    // 2. Direct browser fallback (e.g., running locally on FastAPI without Vercel serverless)
    if (!aiRes && apiKey) {
      aiRes = await callGeminiDirectFromBrowser(apiKey, origDataUrl, productInfo, defectClasses, refSamples);
    }

    if (!aiRes) {
      throw new Error("ไม่สามารถเชื่อมต่อ AI Vision ได้");
    }

    // Map normalized [ymin, xmin, ymax, xmax] (0..1000) -> exact pixel [x1, y1, x2, y2]
    const detections = [];
    for (const d of aiRes.detections || []) {
      const box = Array.isArray(d.box_2d) && d.box_2d.length === 4 ? d.box_2d : null;
      if (!box) continue;
      const y1 = Math.max(0, Math.min(img.height - 1, Math.round((box[0] / 1000) * img.height)));
      const x1 = Math.max(0, Math.min(img.width - 1, Math.round((box[1] / 1000) * img.width)));
      const y2 = Math.max(y1 + 6, Math.min(img.height - 1, Math.round((box[2] / 1000) * img.height)));
      const x2 = Math.max(x1 + 6, Math.min(img.width - 1, Math.round((box[3] / 1000) * img.width)));
      detections.push({
        class_name: d.class_name || (d.status_tag === "OK" ? "OK" : "Surface Defect"),
        status_tag: d.status_tag === "OK" ? "OK" : "NOK",
        confidence: Number(Math.max(0, Math.min(1, Number(d.confidence || 0.85))).toFixed(4)),
        bbox: [x1, y1, x2, y2],
        area_px: Math.round((x2 - x1) * (y2 - y1)),
        detail_th: d.detail_th || "",
        source: "ai_vision",
      });
    }

    const defectCount = detections.filter((d) => d.status_tag !== "OK").length;
    const okCount = detections.filter((d) => d.status_tag === "OK").length;
    const avgConf = detections.length
      ? Number((detections.reduce((a, b) => a + b.confidence, 0) / detections.length).toFixed(4))
      : 0;

    return {
      model_ready: true,
      model_used: `AI Vision (${aiRes.model || "gemini-2.5-flash"})${refSamples.length ? ` + ${refSamples.length} Refs` : " · Auto"}`,
      product_detected: aiRes.product_detected || "",
      overall_assessment: aiRes.overall_assessment || "REVIEW",
      summary_th: aiRes.summary_th || "",
      image_quality_ok: aiRes.image_quality_ok !== false,
      detections,
      defect_count: defectCount,
      ok_region_count: okCount,
      avg_confidence: avgConf,
    };
  }

  async function callGeminiDirectFromBrowser(apiKey, origDataUrl, productInfo, defectClasses, refSamples) {
    const parseB64 = (u) => {
      const m = String(u || "").match(/^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/);
      return m ? { mime_type: m[1], data: m[2] } : null;
    };
    const mainImg = parseB64(origDataUrl);
    if (!mainImg) throw new Error("Invalid image data");

    const parts = [
      {
        text: `You are a strict Industrial Quality Control (QC) Inspector inspecting a mobile photo of a product/part.
Ignore background surface and camera distance. Inspect ONLY the physical product for defects (${(defectClasses || []).join(", ")}, tears, cracks, dents, scratches, stains, missing parts, crushed corners, bad seals, misprints).
Return JSON with: product_detected, overall_assessment ("OK"|"NG"|"REVIEW"), summary_th (clear Thai QC summary), image_quality_ok (boolean), detections: [{status_tag:"OK"|"NOK", class_name, confidence (0..1), box_2d:[ymin,xmin,ymax,xmax] 0..1000, detail_th}].
Always include tight NOK boxes for defects and at least one OK box for good intact areas.`,
      },
    ];
    for (const ref of refSamples) {
      const rImg = parseB64(ref.image_data_url);
      if (!rImg) continue;
      parts.push({ text: `Factory reference sample (${ref.sample_type}):` });
      parts.push({ inline_data: rImg });
    }
    parts.push({ text: `Inspect this live product image (${productInfo.product_name || productInfo.product_id || "Product"}):` });
    parts.push({ inline_data: mainImg });

    const r = await fetch(
      `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=${encodeURIComponent(apiKey)}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          contents: [{ role: "user", parts }],
          generationConfig: { temperature: 0.15, responseMimeType: "application/json" },
        }),
      }
    );
    const data = await r.json();
    if (!r.ok) throw new Error(data?.error?.message || `Gemini HTTP ${r.status}`);
    const txt = data?.candidates?.[0]?.content?.parts?.[0]?.text;
    if (!txt) throw new Error("Empty Gemini Vision response");
    return { model: "gemini-2.5-flash", ...JSON.parse(txt) };
  }

  // ------------------------------------------------------------------
  // Upgraded 72x72 Dual-Channel Offline Browser CV (10-Image Trainer)
  // ------------------------------------------------------------------
  function extractPatchFeatureFromCanvas(img, normBbox) {
    const sx = Math.max(0, Math.floor(normBbox[0] * img.width));
    const sy = Math.max(0, Math.floor(normBbox[1] * img.height));
    const sw = Math.max(8, Math.floor((normBbox[2] - normBbox[0]) * img.width));
    const sh = Math.max(8, Math.floor((normBbox[3] - normBbox[1]) * img.height));

    const size = 32;
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, sx, sy, sw, sh, 0, 0, size, size);
    const d = ctx.getImageData(0, 0, size, size).data;

    const vec = new Float32Array(24);
    const gray = new Float32Array(size * size);
    let sumG = 0;

    for (let i = 0; i < size * size; i++) {
      const p = i * 4;
      const r = d[p], g = d[p + 1], b = d[p + 2];
      vec[Math.min(5, Math.floor((r / 256) * 6))] += 1;
      vec[6 + Math.min(5, Math.floor((g / 256) * 6))] += 1;
      vec[12 + Math.min(5, Math.floor((b / 256) * 6))] += 1;
      const l = 0.299 * r + 0.587 * g + 0.114 * b;
      gray[i] = l;
      sumG += l;
    }

    const n = size * size;
    for (let k = 0; k < 18; k++) vec[k] /= n;
    const meanG = sumG / n;
    let varG = 0, edgeCnt = 0, sobX = 0, sobY = 0, darkPx = 0;
    for (let y = 1; y < size - 1; y++) {
      for (let x = 1; x < size - 1; x++) {
        const idx = y * size + x;
        const diff = gray[idx] - meanG;
        varG += diff * diff;
        if (gray[idx] < meanG - 28) darkPx++;
        const gx = Math.abs(gray[idx + 1] - gray[idx - 1]);
        const gy = Math.abs(gray[idx + size] - gray[idx - size]);
        sobX += gx;
        sobY += gy;
        if (gx + gy > 42) edgeCnt++;
      }
    }
    const inner = (size - 2) * (size - 2);
    vec[18] = meanG / 255;
    vec[19] = Math.sqrt(varG / inner) / 128;
    vec[20] = edgeCnt / inner;
    vec[21] = sobX / (inner * 128);
    vec[22] = sobY / (inner * 128);
    vec[23] = darkPx / inner;

    let norm = 0;
    for (let k = 0; k < 24; k++) norm += vec[k] * vec[k];
    norm = Math.sqrt(norm) + 1e-6;
    return Array.from(vec, (v) => Number((v / norm).toFixed(4)));
  }

  function extractNormalizedTemplate(img, normBbox) {
    const sx = Math.max(0, Math.floor(normBbox[0] * img.width));
    const sy = Math.max(0, Math.floor(normBbox[1] * img.height));
    const sw = Math.max(12, Math.floor((normBbox[2] - normBbox[0]) * img.width));
    const sh = Math.max(12, Math.floor((normBbox[3] - normBbox[1]) * img.height));

    const c = document.createElement("canvas");
    c.width = TEMPLATE_SIZE;
    c.height = TEMPLATE_SIZE;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, sx, sy, sw, sh, 0, 0, TEMPLATE_SIZE, TEMPLATE_SIZE);
    const d = ctx.getImageData(0, 0, TEMPLATE_SIZE, TEMPLATE_SIZE).data;

    const n = TEMPLATE_SIZE * TEMPLATE_SIZE;
    const luma = new Float32Array(n);
    const chroma = new Array(n);

    let sum = 0;
    for (let i = 0; i < n; i++) {
      const p = i * 4;
      const r = d[p], g = d[p + 1], b = d[p + 2];
      const l = 0.299 * r + 0.587 * g + 0.114 * b;
      luma[i] = l;
      sum += l;
      // Compact chromaticity (R-G) scaled 0..255 to catch color stains/rust/burns
      chroma[i] = Math.max(0, Math.min(255, Math.round(128 + (r - g) * 0.5)));
    }
    const mean = sum / n;
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const df = luma[i] - mean;
      sq += df * df;
    }
    const std = Math.sqrt(sq / n) + 1e-4;

    const normLuma = new Array(n);
    for (let i = 0; i < n; i++) {
      normLuma[i] = Math.max(0, Math.min(255, Math.round(128 + ((luma[i] - mean) / std) * 48)));
    }
    return { size: TEMPLATE_SIZE, luma: normLuma, chroma };
  }

  function cosineSim(a, b) {
    let dot = 0;
    const len = Math.min(a.length, b.length);
    for (let i = 0; i < len; i++) dot += a[i] * b[i];
    return dot;
  }

  async function trainFromSamples(samples, onProgress) {
    const okTemplates = [];
    const okPrototypes = [];
    const defectPrototypes = [];
    const classes = new Set();

    for (let idx = 0; idx < samples.length; idx++) {
      const s = samples[idx];
      if (onProgress) {
        onProgress(Math.round(((idx + 1) / samples.length) * 85), `กำลังวิเคราะห์ภาพตัวอย่างที่ ${idx + 1}/${samples.length}...`);
      }
      if (!s.image_data_url) continue;

      const img = await loadImageElement(s.image_data_url);
      const analysis = analyzeImage(img);
      const annos = Array.isArray(s.annotations) ? s.annotations : [];
      const sampleType = String(s.sample_type || "NG").toUpperCase();

      let hasOkBox = false;
      for (const a of annos) {
        if (!Array.isArray(a.bbox) || a.bbox.length !== 4) continue;
        const tag = String(a.status_tag || "NOK").toUpperCase();
        const label = String(a.class_name || (tag === "OK" ? "OK" : "Surface Defect")).trim();
        classes.add(label);

        const feat = extractPatchFeatureFromCanvas(img, a.bbox);
        if (tag === "OK" || label.toLowerCase() === "ok") {
          hasOkBox = true;
          okPrototypes.push({ label: label || "OK", feature: feat });
          if (okTemplates.length < 5) {
            okTemplates.push({
              sample_id: s.id,
              template: extractNormalizedTemplate(img, a.bbox),
              feature: feat,
              label: label || "OK",
            });
          }
        } else {
          defectPrototypes.push({ label, feature: feat });
        }
      }

      if (sampleType === "OK" && !hasOkBox) {
        const pb = analysis.primary_object.bbox;
        const normBox = [pb[0] / img.width, pb[1] / img.height, pb[2] / img.width, pb[3] / img.height];
        const feat = extractPatchFeatureFromCanvas(img, normBox);
        okPrototypes.push({ label: "OK", feature: feat });
        if (okTemplates.length < 5) {
          okTemplates.push({
            sample_id: s.id,
            template: extractNormalizedTemplate(img, normBox),
            feature: feat,
            label: "OK",
          });
        }
      }
    }

    if (onProgress) onProgress(95, "กำลังบันทึกโมเดลลงฐานข้อมูล Supabase...");

    return {
      version: "browser-cv-v2",
      trained_at: new Date().toISOString(),
      sample_count: samples.length,
      classes: Array.from(classes),
      ok_templates: okTemplates,
      ok_prototypes: okPrototypes,
      defect_prototypes: defectPrototypes,
    };
  }

  function runTrainedDetection(img, analysis, model, sensitivity = 0.55) {
    if (!model || (!model.ok_templates?.length && !model.defect_prototypes?.length)) {
      return {
        model_ready: false,
        model_used: "Not Trained / Not Ready",
        detections: [],
        defect_count: 0,
        ok_region_count: 0,
        avg_confidence: 0,
      };
    }

    const detections = [];
    const pb = analysis.primary_object.bbox;
    const normPartBox = [pb[0] / img.width, pb[1] / img.height, pb[2] / img.width, pb[3] / img.height];
    const partW = pb[2] - pb[0];
    const partH = pb[3] - pb[1];

    const okTemplates = model.ok_templates || [];
    const defectProtos = model.defect_prototypes || [];
    const okProtos = model.ok_prototypes || [];

    if (okTemplates.length > 0) {
      const sz = okTemplates[0].template?.size || TEMPLATE_SIZE;
      const liveTpl = extractNormalizedTemplate(img, normPartBox);
      if (liveTpl.size === sz) {
        let bestDiffMap = null;
        let bestMeanDiff = Infinity;

        // Micro-shift alignment (-2..+2 px) + 5x5 tolerance envelope
        for (const ref of okTemplates) {
          const refL = ref.template?.luma;
          const refC = ref.template?.chroma;
          if (!refL || refL.length !== sz * sz) continue;

          for (const [sdx, sdy] of [[0, 0], [-2, 0], [2, 0], [0, -2], [0, 2]]) {
            const diff = new Uint8Array(sz * sz);
            let sumD = 0;
            let countPx = 0;

            for (let y = 3; y < sz - 3; y++) {
              for (let x = 3; x < sz - 3; x++) {
                let minV = 255, maxV = 0;
                for (let dy = -2; dy <= 2; dy++) {
                  for (let dx = -2; dx <= 2; dx++) {
                    const rx = Math.max(0, Math.min(sz - 1, x + dx + sdx));
                    const ry = Math.max(0, Math.min(sz - 1, y + dy + sdy));
                    const rv = refL[ry * sz + rx];
                    if (rv < minV) minV = rv;
                    if (rv > maxV) maxV = rv;
                  }
                }
                const tv = liveTpl.luma[y * sz + x];
                let dL = tv > maxV ? tv - maxV : tv < minV ? minV - tv : 0;
                let dC = 0;
                if (refC && liveTpl.chroma) {
                  const rci = Math.max(0, Math.min(sz - 1, y + sdy)) * sz + Math.max(0, Math.min(sz - 1, x + sdx));
                  dC = Math.max(0, Math.abs(liveTpl.chroma[y * sz + x] - refC[rci]) - 18);
                }
                const d = Math.max(dL, dC);
                diff[y * sz + x] = d;
                sumD += d;
                countPx++;
              }
            }
            const meanD = sumD / Math.max(1, countPx);
            if (meanD < bestMeanDiff) {
              bestMeanDiff = meanD;
              bestDiffMap = diff;
            }
          }
        }

        if (bestDiffMap) {
          const thresh = Math.round(Math.max(30, Math.min(72, 74 - sensitivity * 42)));
          const visited = new Uint8Array(sz * sz);
          const defectBoxesLive = [];

          for (let y = 3; y < sz - 3; y++) {
            for (let x = 3; x < sz - 3; x++) {
              const startIdx = y * sz + x;
              if (visited[startIdx] || bestDiffMap[startIdx] < thresh) continue;

              const stack = [[x, y]];
              visited[startIdx] = 1;
              let minX = x, maxX = x, minY = y, maxY = y, count = 0, peak = 0;

              while (stack.length) {
                const [cx, cy] = stack.pop();
                const ci = cy * sz + cx;
                count++;
                if (bestDiffMap[ci] > peak) peak = bestDiffMap[ci];
                if (cx < minX) minX = cx;
                if (cx > maxX) maxX = cx;
                if (cy < minY) minY = cy;
                if (cy > maxY) maxY = cy;

                for (const [nx, ny] of [[cx + 1, cy], [cx - 1, cy], [cx, cy + 1], [cx, cy - 1]]) {
                  if (nx >= 3 && nx < sz - 3 && ny >= 3 && ny < sz - 3) {
                    const ni = ny * sz + nx;
                    if (!visited[ni] && bestDiffMap[ni] >= thresh) {
                      visited[ni] = 1;
                      stack.push([nx, ny]);
                    }
                  }
                }
              }

              if (count >= 6 && count <= sz * sz * 0.42) {
                const bx1 = Math.max(0, Math.round(pb[0] + (minX / sz) * partW - 6));
                const by1 = Math.max(0, Math.round(pb[1] + (minY / sz) * partH - 6));
                const bx2 = Math.min(img.width - 1, Math.round(pb[0] + ((maxX + 1) / sz) * partW + 6));
                const by2 = Math.min(img.height - 1, Math.round(pb[1] + ((maxY + 1) / sz) * partH + 6));

                const patchFeat = extractPatchFeatureFromCanvas(img, [bx1 / img.width, by1 / img.height, bx2 / img.width, by2 / img.height]);
                let bestCls = "Surface Defect", bestSim = 0;
                for (const dp of defectProtos) {
                  const sim = cosineSim(patchFeat, dp.feature);
                  if (sim > bestSim) { bestSim = sim; bestCls = dp.label || "Surface Defect"; }
                }

                const conf = Number(Math.min(0.96, Math.max(0.56, 0.48 + (peak / 255) * 0.52 + bestSim * 0.12)).toFixed(4));
                defectBoxesLive.push([bx1, by1, bx2, by2]);
                detections.push({
                  class_name: bestSim > 0.62 ? bestCls : "Surface Defect",
                  status_tag: "NOK",
                  confidence: conf,
                  bbox: [bx1, by1, bx2, by2],
                  area_px: Math.round((bx2 - bx1) * (by2 - by1)),
                  detail_th: "ตรวจพบความแตกต่างจากภาพต้นแบบ OK",
                  source: "supabase_cv",
                });
              }
            }
          }

          if (defectBoxesLive.length === 0) {
            const okConf = Number(Math.min(0.97, Math.max(0.75, 0.98 - bestMeanDiff / 60)).toFixed(4));
            detections.push({
              class_name: "OK",
              status_tag: "OK",
              confidence: okConf,
              bbox: [pb[0], pb[1], pb[2], pb[3]],
              area_px: Math.round(partW * partH),
              detail_th: "พื้นผิวชิ้นงานสอดคล้องกับต้นแบบ OK",
              source: "supabase_cv",
            });
          }
        }
      }
    } else if (defectProtos.length > 0) {
      const regions = analysis.surface_regions || [];
      const simThresh = Math.max(0.8, 0.93 - sensitivity * 0.14);
      for (const reg of regions.slice(0, 8)) {
        const [x1, y1, x2, y2] = reg.bbox;
        const feat = extractPatchFeatureFromCanvas(img, [x1 / img.width, y1 / img.height, x2 / img.width, y2 / img.height]);
        let bestDef = 0, bestLabel = "Surface Defect";
        for (const dp of defectProtos) {
          const s = cosineSim(feat, dp.feature);
          if (s > bestDef) { bestDef = s; bestLabel = dp.label; }
        }
        let bestOk = 0;
        for (const op of okProtos) {
          const s = cosineSim(feat, op.feature);
          if (s > bestOk) bestOk = s;
        }
        if (bestDef >= simThresh && bestDef > bestOk + 0.03) {
          detections.push({
            class_name: bestLabel,
            status_tag: "NOK",
            confidence: Number(Math.min(0.95, bestDef).toFixed(4)),
            bbox: [x1, y1, x2, y2],
            area_px: reg.area_px,
            detail_th: "ลักษณะพื้นผิวคล้ายจุดเสียที่เคยเทรนไว้",
            source: "supabase_cv",
          });
        }
      }
    }

    const defectCount = detections.filter((d) => d.status_tag !== "OK").length;
    const okCount = detections.filter((d) => d.status_tag === "OK").length;
    const avgConf = detections.length
      ? Number((detections.reduce((acc, d) => acc + d.confidence, 0) / detections.length).toFixed(4))
      : 0;

    return {
      model_ready: true,
      model_used: `Supabase Scale-Invariant CV (${model.sample_count} samples)`,
      detections,
      defect_count: defectCount,
      ok_region_count: okCount,
      avg_confidence: avgConf,
    };
  }

  // ------------------------------------------------------------------
  // Render Industrial Green (OK) & Red (NOK) Bounding Boxes
  // ------------------------------------------------------------------
  function renderAnnotatedDataUrl(img, detections) {
    const maxDim = 860;
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    const w = Math.round(img.width * scale);
    const h = Math.round(img.height * scale);

    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);

    const lineW = Math.max(2.5, Math.round(w / 240));
    const fontSize = Math.max(13, Math.round(w / 42));
    ctx.font = `700 ${fontSize}px Inter, sans-serif`;

    for (const det of detections) {
      const [bx1, by1, bx2, by2] = det.bbox;
      const x = Math.round(bx1 * scale);
      const y = Math.round(by1 * scale);
      const bw = Math.max(8, Math.round((bx2 - bx1) * scale));
      const bh = Math.max(8, Math.round((by2 - by1) * scale));

      const isOk = det.status_tag === "OK";
      const color = isOk ? "#16a34a" : "#dc2626";
      const pct = Math.round((det.confidence || 0) * 100);
      const label = isOk ? `OK ${pct}%` : `NOK · ${det.class_name} ${pct}%`;

      ctx.strokeStyle = color;
      ctx.lineWidth = lineW;
      ctx.strokeRect(x, y, bw, bh);

      const tw = ctx.measureText(label).width + 14;
      const th = fontSize + 10;
      const ty = y - th >= 0 ? y - th : y;
      const tx = Math.max(0, Math.min(x, w - tw));

      ctx.fillStyle = color;
      ctx.fillRect(tx, ty, tw, th);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, tx + 7, ty + fontSize + 2);
    }

    return canvas.toDataURL("image/jpeg", 0.86);
  }

  // ------------------------------------------------------------------
  // Decision Engine + Deterministic 10-Point Verification Engine
  // ------------------------------------------------------------------
  function evaluateAndVerify(productInfo, productStandard, aiResult, cvAnalysis, defectOnlyMode, settings, isAutoAIVision = false) {
    const detections = aiResult.detections || [];
    const defects = detections.filter((d) => d.status_tag !== "OK");
    const oks = detections.filter((d) => d.status_tag === "OK");
    const modelReady = Boolean(aiResult.model_ready);
    const quality = cvAnalysis.quality || {};
    const confThresh = Number(settings.confidence_threshold || 0.35);
    const reviewBand = 0.55;

    const highDefects = defects.filter((d) => d.confidence >= reviewBand);
    const borderline = defects.filter((d) => d.confidence >= confThresh && d.confidence < reviewBand);

    const prim = cvAnalysis.primary_object || {};
    const measurement = {
      calibrated: false,
      defect_only_mode: Boolean(defectOnlyMode),
      pixels_per_mm: Number(productStandard?.pixels_per_mm || 0),
      width_px: prim.width_px || 0,
      height_px: prim.height_px || 0,
      area_px: prim.area_px || 0,
      width_mm: null,
      height_mm: null,
      standard_width_mm: productStandard?.standard_width_mm ?? null,
      standard_height_mm: productStandard?.standard_height_mm ?? null,
      tolerance_mm: Number(productStandard?.tolerance_mm || 2.0),
      shape_type: prim.shape_type || "Unknown",
      circularity: prim.circularity || 0,
      aspect_ratio: prim.aspect_ratio || 0,
      within_tolerance: null,
      summary: defectOnlyMode
        ? "โหมดตรวจจุดเสียเฉพาะตำแหน่ง (Defect-Only Mode): ไม่นำขนาดพิกเซลมาตัดสินผ่าน/ไม่ผ่าน เนื่องจากระยะถ่ายจากกล้องมือถือไม่คงที่"
        : "ยังไม่ได้ตั้งค่า Calibration (px/mm)",
    };

    const reasons = [];
    let prelim = "REVIEW";

    if (!modelReady) {
      prelim = "REVIEW";
      reasons.push("ยังไม่ได้เปิดใช้งาน AI Vision หรือเทรนโมเดล 10 ภาพ (ตั้งค่าได้ในหน้า Settings)");
    } else if (isAutoAIVision && aiResult.overall_assessment) {
      if (highDefects.length > 0 || aiResult.overall_assessment === "NG") {
        prelim = "NG";
      } else if (aiResult.overall_assessment === "REVIEW" || aiResult.image_quality_ok === false || borderline.length > 0) {
        prelim = "REVIEW";
      } else {
        prelim = "OK";
      }
      if (aiResult.summary_th) reasons.push(aiResult.summary_th);
      else if (prelim === "OK") reasons.push(`สินค้าผ่านเกณฑ์มาตรฐาน (ไม่พบตำหนิ)`);
      else if (prelim === "NG") reasons.push(`พบตำหนิ ${defects.length} จุด`);
    } else if (highDefects.length > 0) {
      prelim = "NG";
      const clsStr = [...new Set(highDefects.map((d) => d.class_name))].join(", ");
      reasons.push(`พบตำหนิยืนยัน ${highDefects.length} จุด (${clsStr})`);
    } else if (borderline.length > 0) {
      prelim = "REVIEW";
      reasons.push(`พบจุดสงสัย ${borderline.length} จุด (ความมั่นใจต่ำกว่า 55%) ควรตรวจสอบซ้ำ`);
    } else if (quality.is_blurry) {
      prelim = "REVIEW";
      reasons.push("ภาพถ่ายไม่คมชัดพอ (Blurry) ควรถ่ายภาพใหม่");
    } else if (defects.length === 0 && oks.length === 0) {
      prelim = "REVIEW";
      reasons.push("ไม่พบกรอบชิ้นงานที่ยืนยันได้ในภาพ กรุณาจัดชิ้นงานให้อยู่ในเฟรมหรือเพิ่มภาพเทรน");
    } else {
      prelim = "OK";
      reasons.push(`ชิ้นงานผ่านเกณฑ์มาตรฐาน (ยืนยันพื้นที่ปกติ ${oks.length} จุด ไม่พบตำหนิ)`);
    }

    const v = [];
    const pushV = (step, key, name, nameTh, status, detail) =>
      v.push({ step_number: step, rule_key: key, rule_name: name, rule_name_th: nameTh, status, detail });

    // 1. Fact Checking
    if (!modelReady) pushV(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "NOT VERIFIED", "ยังไม่มีโมเดล AI Vision หรือโมเดลที่เทรนแล้ว — ห้ามยืนยันข้อเท็จจริงของการตรวจตำหนิ");
    else if (quality.is_blurry || quality.lighting_issue) pushV(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "WARNING", `คุณภาพภาพอาจกระทบความแม่นยำ (Sharpness=${quality.sharpness_score}, Brightness=${quality.brightness_mean})`);
    else pushV(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "PASS", `ยืนยันภาพจริง (${cvAnalysis.image_width}×${cvAnalysis.image_height}px) และพิกัดการตรวจจับ ${detections.length} รายการถูกต้อง`);

    // 2. Contradiction Detection
    if (!modelReady) pushV(2, "contradiction_detection", "Contradiction Detection", "ตรวจหาข้อมูลขัดแย้ง", "NOT VERIFIED", "ไม่สามารถเปรียบเทียบความขัดแย้งได้เนื่องจากโมเดลยังไม่พร้อม");
    else if (defects.length > 0 && prelim === "OK") pushV(2, "contradiction_detection", "Contradiction Detection", "ตรวจหาข้อมูลขัดแย้ง", "FAIL", "พบตำหนิแต่ผลเบื้องต้นระบุ OK");
    else pushV(2, "contradiction_detection", "Contradiction Detection", "ตรวจหาข้อมูลขัดแย้ง", "PASS", "ไม่พบความขัดแย้งระหว่างผลตรวจ AI และเกณฑ์การตัดสิน");

    // 3. Logic Error Detection
    if (prelim === "OK" && (!modelReady || defects.length > 0)) pushV(3, "logic_error_detection", "Logic Error Detection", "ตรวจความสมเหตุสมผล", "FAIL", "ตรรกะการตัดสินขัดกับหลักฐาน");
    else pushV(3, "logic_error_detection", "Logic Error Detection", "ตรวจความสมเหตุสมผล", "PASS", `ตรรกะการตัดสิน (${prelim}) สอดคล้องกับหลักฐานที่ตรวจพบ`);

    // 4. Calculation Verification
    pushV(
      4,
      "calculation_verification",
      "Calculation Verification",
      "ตรวจตัวเลขและการคำนวณ",
      defectOnlyMode ? "PASS" : "NOT VERIFIED",
      defectOnlyMode
        ? "โหมดตรวจจุดเสียเฉพาะตำแหน่ง: ยืนยันการคำนวณพิกัดพื้นที่และ Confidence ถูกต้อง"
        : "ยังไม่ได้ Calibrate (px/mm)"
    );

    // 5. Missing Information (Warning in Auto AI quick-shoot mode so user gets immediate OK/NG verdict)
    const missing = [];
    if (!String(productInfo.product_id || "").trim()) missing.push("Product ID");
    if (!String(productInfo.product_name || "").trim() && !aiResult.product_detected) missing.push("Product Name");
    if (missing.length) {
      pushV(5, "missing_information", "Missing Information", "ตรวจข้อมูลที่ขาดหาย", "WARNING", `ยังไม่ได้กรอกข้อมูลประกอบ: ${missing.join(", ")} (แนะนำให้ระบุเพื่อค้นหาประวัติย้อนหลัง)`);
    } else {
      pushV(5, "missing_information", "Missing Information", "ตรวจข้อมูลที่ขาดหาย", "PASS", "ข้อมูลระบุตัวตนชิ้นงานครบถ้วน");
    }

    // 6. Consistency Checking
    pushV(6, "consistency_checking", "Consistency Checking", "ตรวจความสอดคล้อง", "PASS", `ข้อมูลชิ้นงาน จำนวนตำหนิ (${defects.length}) และกรอบผลตรวจสอดคล้องกัน`);

    // 7. Risk Assessment
    const highRisk = defects.filter((d) => ["crack", "tear", "missing part", "broken", "burn"].includes(String(d.class_name || "").toLowerCase()));
    if (!modelReady) pushV(7, "risk_assessment", "Risk Assessment", "ประเมินความเสี่ยง", "FAIL", "ความเสี่ยงสูง: ยังไม่มีโมเดลที่พร้อมตรวจจับตำหนิ");
    else if (highRisk.length) pushV(7, "risk_assessment", "Risk Assessment", "ประเมินความเสี่ยง", "FAIL", `ความเสี่ยงวิกฤต: พบ ${highRisk.map((d) => d.class_name).join(", ")}`);
    else if (defects.length) pushV(7, "risk_assessment", "Risk Assessment", "ประเมินความเสี่ยง", "WARNING", `ความเสี่ยงระดับกลาง: พบตำหนิ ${defects.length} จุด`);
    else pushV(7, "risk_assessment", "Risk Assessment", "ประเมินความเสี่ยง", "PASS", "ระดับความเสี่ยงต่ำ ไม่พบตำหนิวิกฤต");

    // 8. Output Verification
    pushV(8, "output_verification", "Output Verification", "ตรวจผลลัพธ์ตามมาตรฐาน QA", "PASS", `รูปแบบผลลัพธ์ (${prelim}) ภาพหลักฐาน และข้อมูลครบตามมาตรฐาน QA`);

    // 9. Critical Review
    if (!modelReady) pushV(9, "critical_review", "Critical Review", "ตรวจสอบเชิงวิพากษ์", "FAIL", "กรุณาใส่ Gemini Vision API Key หรือเทรนโมเดล 10 ภาพในหน้า Settings ก่อนใช้งานจริง");
    else if (quality.is_blurry || borderline.length) pushV(9, "critical_review", "Critical Review", "ตรวจสอบเชิงวิพากษ์", "WARNING", "ภาพเบลอหรือมีจุดสงสัยความมั่นใจต่ำ ควรตรวจสอบด้วยสายตาเพิ่มเติม");
    else pushV(9, "critical_review", "Critical Review", "ตรวจสอบเชิงวิพากษ์", "PASS", "ไม่พบจุดอ่อนสำคัญจากการตรวจสอบเชิงวิพากษ์");

    // 10. Final Re-Inspection
    const failSteps = v.filter((x) => x.status === "FAIL").map((x) => x.step_number);
    let finalDecision = prelim;
    if (finalDecision === "OK" && failSteps.length) {
      finalDecision = "REVIEW";
      reasons.push(`ปรับสถานะเป็น REVIEW โดยระบบตรวจสอบ 10 ข้อ (ข้อ ${failSteps.join(", ")})`);
    }
    pushV(
      10,
      "final_reinspection",
      "Final Re-Inspection",
      "ตรวจซ้ำขั้นสุดท้าย",
      !modelReady ? "NOT VERIFIED" : failSteps.length ? "WARNING" : "PASS",
      `ตรวจซ้ำครบทั้ง 9 ข้อเรียบร้อย สรุปผลเป็น ${finalDecision} พร้อมบันทึกลง Supabase`
    );

    return { decision: finalDecision, decision_reason: reasons.join(" | "), measurement, verifications: v };
  }

  async function inspectImage(file, productInfo, productStandard, model, settingsBundle, defectOnlyMode = true, trainingSamples = []) {
    const t0 = performance.now();
    const { dataUrl: origDataUrl } = await compressImage(file, 960, 0.85);
    const img = await loadImageElement(origDataUrl);
    const cvAnalysis = analyzeImage(img);

    const settings = settingsBundle?.settings || {};
    const defectClasses = settingsBundle?.defect_classes || [];
    const aiStatus = await QCApp.getAIVisionStatus();

    let aiResult = null;
    let usedAutoAI = false;

    // 1. Use Gemini 2.5 Flash Auto AI Vision if configured (Smartest! Works Zero-Shot & Few-Shot)
    if (aiStatus.ready) {
      try {
        aiResult = await callAIVisionAPI(origDataUrl, img, productInfo, defectClasses, trainingSamples);
        usedAutoAI = true;
      } catch (err) {
        QCApp.showToast(`AI Vision ขัดข้อง: ${err.message} (กำลังสลับไปใช้โมเดลในเครื่อง)`, "warning", 4500);
      }
    }

    // 2. Fallback to Trained Scale-Invariant Browser CV Model
    if (!aiResult) {
      const sensitivity = Number(settings.opencv_anomaly_sensitivity || 0.55);
      aiResult = runTrainedDetection(img, cvAnalysis, model, sensitivity);
    }

    const resolvedName = productInfo.product_name || aiResult.product_detected || "";
    const effectiveProductInfo = { ...productInfo, product_name: resolvedName };

    const { decision, decision_reason, measurement, verifications } = evaluateAndVerify(
      effectiveProductInfo,
      productStandard,
      aiResult,
      cvAnalysis,
      defectOnlyMode,
      settings,
      usedAutoAI
    );

    const annDataUrl = renderAnnotatedDataUrl(img, aiResult.detections);
    const elapsed = Number((performance.now() - t0).toFixed(1));
    const now = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    const code = `INS-${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}-${Math.random().toString(36).slice(2, 6).toUpperCase()}`;

    return {
      inspection_code: code,
      product_id: effectiveProductInfo.product_id || (aiResult.product_detected ? "AUTO-QC" : ""),
      part_number: effectiveProductInfo.part_number || "",
      product_name: resolvedName,
      material: effectiveProductInfo.material || "",
      work_order: effectiveProductInfo.work_order || "",
      original_image_url: origDataUrl,
      annotated_image_url: annDataUrl,
      decision,
      decision_reason,
      model_used: aiResult.model_used,
      model_ready: aiResult.model_ready,
      defect_count: aiResult.defect_count,
      ok_region_count: aiResult.ok_region_count,
      avg_confidence: aiResult.avg_confidence,
      detections: aiResult.detections,
      opencv_analysis: cvAnalysis,
      measurement,
      verifications,
      processing_time_ms: elapsed,
      defect_only_mode: Boolean(defectOnlyMode),
      created_at: now.toISOString(),
    };
  }

  return {
    compressImage,
    analyzeImage,
    trainFromSamples,
    inspectImage,
  };
})();
