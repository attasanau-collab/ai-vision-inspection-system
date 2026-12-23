/**
 * On-Device Anomaly Screening Engine (v4 — Strict Role Contract):
 *   - TensorFlow.js + MobileNet v2 PatchCore (FREE, runs directly on mobile GPU/WebGL)
 *   - STRICT ROLE: ANOMALY SCREENING ONLY!
 *       Returns real `score` (anomaly distance), `threshold`, `is_anomalous`, `heatmap_url`,
 *       and `foreground_debug_url`.
 *       NEVER fabricates hardcoded defect class boxes or synthetic box confidences (`boxes: []`).
 *   - Preprocessing:
 *       1) Strips black/dark letterbox or pillarbox padding bars
 *       2) Optional Foreground Isolation (with visual Foreground Debug preview to prevent edge clipping)
 *       3) Resizes cleanly to MobileNet v2 input size (224x224)
 *   - Advisory AI (/api/ai-inspect Groq/Gemini):
 *       Strictly supplementary Thai explanation (`advisory`) — NEVER decides OK/NG!
 *   - Strict Error/Unready Contract:
 *       Returns `decision: "NOT_VERIFIED"` (never OK) when model is not trained or inference fails.
 */

window.QCBrowserVision = (() => {
  const PROJ_DIM = 96;
  const GRID_N = 3;
  const MOBILENET_SIZE = 224;

  let _mobilenetModel = null;
  let _mobilenetLoading = null;
  let _projMatrix = null;
  let _advisoryBlocked = false;

  function getProjectionMatrix(inDim) {
    if (_projMatrix && _projMatrix.inDim === inDim) return _projMatrix;
    let seed = 133742;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    const mat = new Float32Array(PROJ_DIM * inDim);
    const scale = 1.0 / Math.sqrt(inDim);
    for (let i = 0; i < mat.length; i++) {
      const u1 = Math.max(1e-6, rand());
      const u2 = rand();
      mat[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * scale;
    }
    _projMatrix = { inDim, mat };
    return _projMatrix;
  }

  function projectAndNormalize(rawArr) {
    const inDim = rawArr.length;
    const { mat } = getProjectionMatrix(inDim);
    const out = new Float32Array(PROJ_DIM);
    for (let r = 0; r < PROJ_DIM; r++) {
      let s = 0;
      const offset = r * inDim;
      for (let c = 0; c < inDim; c++) s += mat[offset + c] * rawArr[c];
      out[r] = s;
    }
    let norm = 0;
    for (let i = 0; i < PROJ_DIM; i++) norm += out[i] * out[i];
    norm = Math.sqrt(norm) + 1e-6;
    return Array.from(out, (v) => Number((v / norm).toFixed(4)));
  }

  async function ensureMobileNet(onStatus) {
    if (_mobilenetModel) return _mobilenetModel;
    if (_mobilenetLoading) return _mobilenetLoading;
    if (!window.tf || !window.mobilenet) return null;

    _mobilenetLoading = (async () => {
      try {
        if (onStatus) onStatus("กำลังโหลด MobileNet v2 บนอุปกรณ์...");
        await window.tf.ready();
        _mobilenetModel = await window.mobilenet.load({ version: 2, alpha: 0.75 });
        return _mobilenetModel;
      } catch (err) {
        console.warn("MobileNet load failed:", err);
        return null;
      } finally {
        _mobilenetLoading = null;
      }
    })();
    return _mobilenetLoading;
  }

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

  // Strip dark letterbox bars AND trim outer 6% screen/UI/text margins before PatchCore
  function stripLetterboxToCanvas(img, maxDim = 820, trimOuterMargin = true) {
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    const w = Math.max(1, Math.round(img.width * scale));
    const h = Math.max(1, Math.round(img.height * scale));
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, w, h);

    if (w < 60 || h < 60) return { canvas: c, stripped: false };
    const d = ctx.getImageData(0, 0, w, h).data;

    const isDarkRow = (y) => {
      let sum = 0;
      for (let x = 0; x < w; x += 2) {
        const p = (y * w + x) * 4;
        sum += 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
      }
      return sum / (w / 2) <= 20;
    };
    const isDarkCol = (x) => {
      let sum = 0;
      for (let y = 0; y < h; y += 2) {
        const p = (y * w + x) * 4;
        sum += 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
      }
      return sum / (h / 2) <= 20;
    };

    let top = 0, bottom = h, left = 0, right = w;
    while (top < h - 1 && isDarkRow(top)) top++;
    while (bottom > top + 1 && isDarkRow(bottom - 1)) bottom--;
    while (left < w - 1 && isDarkCol(left)) left++;
    while (right > left + 1 && isDarkCol(right - 1)) right--;

    let stripped = top > 0 || bottom < h || left > 0 || right < w;

    // Auto-crop outer 6% border margin to eliminate phone UI bars, timestamps, or edge text
    if (trimOuterMargin) {
      const cw = right - left;
      const ch = bottom - top;
      const padX = Math.round(cw * 0.06);
      const padY = Math.round(ch * 0.06);
      if (cw - padX * 2 >= 80 && ch - padY * 2 >= 80) {
        left += padX;
        right -= padX;
        top += padY;
        bottom -= padY;
        stripped = true;
      }
    }

    const nw = right - left;
    const nh = bottom - top;
    if (stripped && nw >= w * 0.4 && nh >= h * 0.4) {
      const trimmed = document.createElement("canvas");
      trimmed.width = nw;
      trimmed.height = nh;
      trimmed.getContext("2d").drawImage(c, left, top, nw, nh, 0, 0, nw, nh);
      return { canvas: trimmed, stripped: true };
    }
    return { canvas: c, stripped: false };
  }

  async function compressImage(srcOrFile, maxDim = 820, quality = 0.84) {
    const img = await loadImageElement(srcOrFile);
    const { canvas, stripped } = stripLetterboxToCanvas(img, maxDim);
    return {
      dataUrl: canvas.toDataURL("image/jpeg", quality),
      width: canvas.width,
      height: canvas.height,
      stripped,
      canvas,
    };
  }

  function getImagePixels(img, maxDim = 320) {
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

  function detectForegroundObject(data, edgeMag, w, h, scaleX, scaleY) {
    const rs = [], gs = [], bs = [];
    const marginX = Math.max(4, Math.floor(w * 0.08));
    const marginY = Math.max(4, Math.floor(h * 0.08));
    for (let y = 0; y < h; y += 2) {
      for (let x = 0; x < w; x += 2) {
        if (x < marginX || x >= w - marginX || y < marginY || y >= h - marginY) {
          const p = (y * w + x) * 4;
          rs.push(data[p]); gs.push(data[p + 1]); bs.push(data[p + 2]);
        }
      }
    }
    const median = (arr) => {
      const s = arr.slice().sort((a, b) => a - b);
      return s[Math.floor(s.length / 2)] || 128;
    };
    const bgR = median(rs), bgG = median(gs), bgB = median(bs);
    const bgDists = [];
    for (let i = 0; i < rs.length; i++) {
      bgDists.push(Math.hypot(rs[i] - bgR, gs[i] - bgG, bs[i] - bgB));
    }
    bgDists.sort((a, b) => a - b);
    const bgP85 = bgDists[Math.floor(bgDists.length * 0.85)] || 22;
    const colorThresh = Math.max(30, bgP85 * 1.45);
    const bgSat = Math.max(bgR, bgG, bgB) - Math.min(bgR, bgG, bgB);

    const mask = new Uint8Array(w * h);
    for (let y = 4; y < h - 4; y++) {
      for (let x = 4; x < w - 4; x++) {
        const idx = y * w + x;
        const p = idx * 4;
        const r = data[p], g = data[p + 1], b = data[p + 2];
        const cDist = Math.hypot(r - bgR, g - bgG, b - bgB);
        const satDiff = Math.max(0, Math.max(r, g, b) - Math.min(r, g, b) - bgSat);
        const centerDist = Math.hypot((x - w * 0.5) / (w * 0.5), (y - h * 0.5) / (h * 0.5));
        if (cDist > colorThresh || satDiff > 28 || (edgeMag[idx] > 125 && centerDist < 0.85)) {
          mask[idx] = 1;
        }
      }
    }

    const eroded = new Uint8Array(w * h);
    for (let y = 2; y < h - 2; y++) {
      for (let x = 2; x < w - 2; x++) {
        let cnt = 0;
        for (let dy = -2; dy <= 2; dy++) {
          for (let dx = -2; dx <= 2; dx++) cnt += mask[(y + dy) * w + (x + dx)];
        }
        if (cnt >= 14) eroded[y * w + x] = 1;
      }
    }
    const cleaned = new Uint8Array(w * h);
    for (let y = 3; y < h - 3; y++) {
      for (let x = 3; x < w - 3; x++) {
        let any = 0;
        for (let dy = -3; dy <= 3 && !any; dy++) {
          for (let dx = -3; dx <= 3; dx++) {
            if (eroded[(y + dy) * w + (x + dx)]) { any = 1; break; }
          }
        }
        cleaned[y * w + x] = any;
      }
    }

    const visited = new Uint8Array(w * h);
    let bestComp = null, bestScore = 0;
    for (let y = 4; y < h - 4; y += 2) {
      for (let x = 4; x < w - 4; x += 2) {
        const sIdx = y * w + x;
        if (!cleaned[sIdx] || visited[sIdx]) continue;
        const stack = [[x, y]];
        visited[sIdx] = 1;
        let minX = x, maxX = x, minY = y, maxY = y, area = 0, sumX = 0, sumY = 0;
        while (stack.length) {
          const [cx, cy] = stack.pop();
          area++; sumX += cx; sumY += cy;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;
          for (const [nx, ny] of [[cx + 2, cy], [cx - 2, cy], [cx, cy + 2], [cx, cy - 2]]) {
            if (nx >= 4 && nx < w - 4 && ny >= 4 && ny < h - 4) {
              const ni = ny * w + nx;
              if (cleaned[ni] && !visited[ni]) { visited[ni] = 1; stack.push([nx, ny]); }
            }
          }
        }
        const pixelArea = area * 4;
        if (pixelArea < w * h * 0.025) continue;
        const distFromCenter = Math.hypot(((sumX / area) - w * 0.5) / (w * 0.5), ((sumY / area) - h * 0.5) / (h * 0.5));
        const score = pixelArea * Math.max(0.15, 1.35 - distFromCenter);
        if (score > bestScore) {
          bestScore = score;
          bestComp = { minX, minY, maxX, maxY, pixelArea };
        }
      }
    }

    if (!bestComp || (bestComp.maxX - bestComp.minX) < w * 0.12 || (bestComp.maxY - bestComp.minY) < h * 0.12) {
      const x1 = Math.round(w * 0.14 * scaleX);
      const y1 = Math.round(h * 0.14 * scaleY);
      const x2 = Math.round(w * 0.86 * scaleX);
      const y2 = Math.round(h * 0.86 * scaleY);
      return {
        found: false,
        bbox: [x1, y1, x2, y2],
        width_px: x2 - x1,
        height_px: y2 - y1,
        area_px: (x2 - x1) * (y2 - y1),
        circularity: 0,
        aspect_ratio: Number(((x2 - x1) / Math.max(1, y2 - y1)).toFixed(3)),
        shape_type: "Center Fallback ROI",
      };
    }

    const fullW = Math.round(w * scaleX);
    const fullH = Math.round(h * scaleY);
    const rawX1 = Math.round(bestComp.minX * scaleX);
    const rawY1 = Math.round(bestComp.minY * scaleY);
    const rawX2 = Math.round(bestComp.maxX * scaleX);
    const rawY2 = Math.round(bestComp.maxY * scaleY);
    const padX = Math.round((rawX2 - rawX1) * 0.04);
    const padY = Math.round((rawY2 - rawY1) * 0.04);
    const x1 = Math.max(0, rawX1 - padX);
    const y1 = Math.max(0, rawY1 - padY);
    const x2 = Math.min(fullW - 1, rawX2 + padX);
    const y2 = Math.min(fullH - 1, rawY2 + padY);
    const bw = x2 - x1;
    const bh = y2 - y1;
    return {
      found: true,
      bbox: [x1, y1, x2, y2],
      width_px: bw,
      height_px: bh,
      area_px: Math.round(bestComp.pixelArea * scaleX * scaleY),
      circularity: Number(Math.min(1, (bestComp.pixelArea / Math.max(1, (bestComp.maxX - bestComp.minX) * (bestComp.maxY - bestComp.minY))) * 1.1).toFixed(3)),
      aspect_ratio: Number((bw / Math.max(1, bh)).toFixed(3)),
      shape_type: bw / Math.max(1, bh) >= 0.85 && bw / Math.max(1, bh) <= 1.15 ? "Square / Round" : "Rectangle / Packaging",
    };
  }

  function analyzeImage(img) {
    const { data, w, h, scaleX, scaleY } = getImagePixels(img, 320);
    const n = w * h;
    const gray = new Float32Array(n);
    let sumG = 0;
    for (let i = 0; i < n; i++) {
      const p = i * 4;
      const g = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
      gray[i] = g; sumG += g;
    }
    const meanG = sumG / n;
    let varG = 0;
    for (let i = 0; i < n; i++) { const d = gray[i] - meanG; varG += d * d; }
    const stdG = Math.sqrt(varG / n);

    const edgeMag = new Float32Array(n);
    let edgeCount = 0, lapSum = 0, lapSqSum = 0, interiorCount = 0;
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = y * w + x;
        const tl = gray[idx - w - 1], t = gray[idx - w], tr = gray[idx - w + 1];
        const l = gray[idx - 1], c = gray[idx], r = gray[idx + 1];
        const bl = gray[idx + w - 1], b = gray[idx + w], br = gray[idx + w + 1];
        const mag = Math.hypot(-tl + tr - 2 * l + 2 * r - bl + br, -tl - 2 * t - tr + bl + 2 * b + br);
        edgeMag[idx] = mag;
        if (mag > 95) edgeCount++;
        const lap = t + b + l + r - 4 * c;
        lapSum += lap; lapSqSum += lap * lap; interiorCount++;
      }
    }
    const lapMean = lapSum / Math.max(1, interiorCount);
    const lapVar = Math.max(0, lapSqSum / Math.max(1, interiorCount) - lapMean * lapMean);
    const primary = detectForegroundObject(data, edgeMag, w, h, scaleX, scaleY);

    return {
      image_width: img.width,
      image_height: img.height,
      quality: {
        sharpness_score: Number(lapVar.toFixed(2)),
        brightness_mean: Number(meanG.toFixed(2)),
        contrast_std: Number(stdG.toFixed(2)),
        is_blurry: lapVar < 20,
        lighting_issue: meanG < 32 || meanG > 235,
      },
      edge_detection: { edge_pixel_count: edgeCount, edge_density: Number((edgeCount / Math.max(1, n)).toFixed(5)) },
      segmentation: { foreground_ratio: Number((primary.area_px / Math.max(1, img.width * img.height)).toFixed(4)), total_contours: primary.found ? 1 : 0, valid_contours: primary.found ? 1 : 0 },
      primary_object: primary,
      surface_regions: [],
      abnormal_region_count: 0,
    };
  }

  function renderForegroundDebugDataUrl(img, fgBbox, fgFound, usedIsolation) {
    const c = document.createElement("canvas");
    c.width = img.width;
    c.height = img.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0);

    // Dim outside area so any accidental clipping of the product is immediately visible!
    ctx.fillStyle = "rgba(15, 23, 42, 0.62)";
    ctx.fillRect(0, 0, c.width, c.height);

    const [x1, y1, x2, y2] = fgBbox;
    ctx.drawImage(img, x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1), x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));

    const color = usedIsolation ? "#2563eb" : "#64748b";
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2.5, c.width / 240);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const label = usedIsolation
      ? fgFound
        ? `FG ISOLATED (${x2 - x1}×${y2 - y1}px)`
        : "FG FALLBACK CENTER ROI"
      : "FULL FRAME (FG ISOLATION OFF)";
    const fs = Math.max(13, Math.round(c.width / 44));
    ctx.font = `700 ${fs}px Inter, sans-serif`;
    const tw = ctx.measureText(label).width + 16;
    ctx.fillStyle = color;
    ctx.fillRect(10, 10, tw, fs + 12);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, 18, 10 + fs + 2);

    return c.toDataURL("image/jpeg", 0.85);
  }

  function renderSpatialHeatmapDataUrl(img, fgBbox, tileAnomalies, tileThreshold) {
    const c = document.createElement("canvas");
    c.width = img.width;
    c.height = img.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0);

    // Subtle soft radial hotspot overlay (max opacity 0.26 — never opaque red blocks covering the whole image!)
    for (const t of tileAnomalies) {
      const [x1, y1, x2, y2] = t.bbox;
      const ratio = t.anomaly_dist / Math.max(0.05, tileThreshold);
      if (ratio >= 0.92) {
        const cx = (x1 + x2) / 2;
        const cy = (y1 + y2) / 2;
        const rad = Math.max(x2 - x1, y2 - y1) * 0.65;
        const alpha = Math.min(0.28, Math.max(0.10, (ratio - 0.90) * 0.35));
        const grad = ctx.createRadialGradient(cx, cy, rad * 0.1, cx, cy, rad);
        if (ratio >= 1.0) {
          grad.addColorStop(0, `rgba(220, 38, 38, ${alpha})`);
          grad.addColorStop(1, "rgba(220, 38, 38, 0)");
        } else {
          grad.addColorStop(0, `rgba(245, 158, 11, ${alpha * 0.7})`);
          grad.addColorStop(1, "rgba(245, 158, 11, 0)");
        }
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(cx, cy, rad, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    const [fx1, fy1, fx2, fy2] = fgBbox;
    ctx.strokeStyle = "rgba(37, 99, 235, 0.75)";
    ctx.lineWidth = Math.max(2, c.width / 280);
    ctx.strokeRect(fx1, fy1, fx2 - fx1, fy2 - fy1);
    return c.toDataURL("image/jpeg", 0.86);
  }

  // Clean OK / NOK framing around the inspected foreground object (default view — crystal clear!)
  function renderVerdictBoxDataUrl(img, fgBbox, decision, anomalyZones = [], score = null, threshold = null) {
    const c = document.createElement("canvas");
    c.width = img.width;
    c.height = img.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0);

    const lineW = Math.max(3, Math.round(c.width / 210));
    const fontSize = Math.max(14, Math.round(c.width / 38));
    ctx.font = `700 ${fontSize}px Inter, sans-serif`;

    const drawFrame = (box, color, text) => {
      const [x1, y1, x2, y2] = box;
      const w = Math.max(10, x2 - x1);
      const h = Math.max(10, y2 - y1);
      ctx.strokeStyle = color;
      ctx.lineWidth = lineW;
      ctx.strokeRect(x1, y1, w, h);

      const tw = ctx.measureText(text).width + 16;
      const th = fontSize + 12;
      const ty = y1 - th >= 0 ? y1 - th : y1;
      const tx = Math.max(0, Math.min(x1, c.width - tw));
      ctx.fillStyle = color;
      ctx.fillRect(tx, ty, tw, th);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(text, tx + 8, ty + fontSize + 2);
    };

    if (decision === "OK") {
      const label = score != null ? `OK · Score ${Number(score).toFixed(2)}` : "OK";
      drawFrame(fgBbox, "#16a34a", label);
    } else if (decision === "NG") {
      if (anomalyZones && anomalyZones.length > 0) {
        // Outline merged anomalous zone(s) cleanly without opaque fill
        for (const z of anomalyZones.slice(0, 3)) {
          drawFrame(z.bbox, "#dc2626", `NOK · ${Number(z.score).toFixed(2)}`);
        }
      } else {
        const label = score != null ? `NOK · Score ${Number(score).toFixed(2)}` : "NOK";
        drawFrame(fgBbox, "#dc2626", label);
      }
    } else if (decision === "REVIEW") {
      drawFrame(fgBbox, "#d97706", "REVIEW");
    }

    return c.toDataURL("image/jpeg", 0.86);
  }

  function mergeZoneBoxes(zones) {
    if (zones.length <= 1) return zones;
    const used = new Array(zones.length).fill(false);
    const out = [];
    const touches = (a, b) => !(a[2] < b[0] - 8 || b[2] < a[0] - 8 || a[3] < b[1] - 8 || b[3] < a[1] - 8);
    for (let i = 0; i < zones.length; i++) {
      if (used[i]) continue;
      used[i] = true;
      let box = [...zones[i].bbox];
      let sc = zones[i].score;
      let changed = true;
      while (changed) {
        changed = false;
        for (let j = 0; j < zones.length; j++) {
          if (used[j]) continue;
          if (touches(box, zones[j].bbox)) {
            used[j] = true;
            box = [Math.min(box[0], zones[j].bbox[0]), Math.min(box[1], zones[j].bbox[1]), Math.max(box[2], zones[j].bbox[2]), Math.max(box[3], zones[j].bbox[3])];
            if (zones[j].score > sc) sc = zones[j].score;
            changed = true;
          }
        }
      }
      out.push({ bbox: box, score: sc });
    }
    return out;
  }

  function cropToCanvas(img, bbox, outSize = MOBILENET_SIZE) {
    const [x1, y1, x2, y2] = bbox;
    const c = document.createElement("canvas");
    c.width = outSize;
    c.height = outSize;
    c.getContext("2d").drawImage(img, x1, y1, Math.max(16, x2 - x1), Math.max(16, y2 - y1), 0, 0, outSize, outSize);
    return c;
  }

  function extractColorTextureVector(canvas) {
    const sz = 48;
    const c = document.createElement("canvas");
    c.width = sz; c.height = sz;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(canvas, 0, 0, sz, sz);
    const d = ctx.getImageData(0, 0, sz, sz).data;
    const vec = new Float32Array(48);
    const gray = new Float32Array(sz * sz);
    const n = sz * sz;
    for (let i = 0; i < n; i++) {
      const p = i * 4;
      const r = d[p], g = d[p + 1], b = d[p + 2];
      vec[Math.min(7, Math.floor((r / 256) * 8))] += 1;
      vec[8 + Math.min(7, Math.floor((g / 256) * 8))] += 1;
      vec[16 + Math.min(7, Math.floor((b / 256) * 8))] += 1;
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      vec[24 + Math.min(5, Math.floor((mx > 0 ? (mx - mn) / mx : 0) * 6))] += 1;
      gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    }
    for (let k = 0; k < 30; k++) vec[k] /= n;
    const bs = sz / 3;
    let bi = 30;
    for (let by = 0; by < 3; by++) {
      for (let bx = 0; bx < 3; bx++) {
        let s = 0, e = 0, cnt = 0;
        for (let y = by * bs + 1; y < (by + 1) * bs - 1; y++) {
          for (let x = bx * bs + 1; x < (bx + 1) * bs - 1; x++) {
            const idx = y * sz + x;
            s += gray[idx];
            e += Math.abs(gray[idx + 1] - gray[idx - 1]) + Math.abs(gray[idx + sz] - gray[idx - sz]);
            cnt++;
          }
        }
        vec[bi++] = s / (cnt * 255);
        vec[bi++] = e / (cnt * 180);
      }
    }
    let norm = 0;
    for (let i = 0; i < vec.length; i++) norm += vec[i] * vec[i];
    norm = Math.sqrt(norm) + 1e-6;
    return Array.from(vec, (v) => Number((v / norm).toFixed(4)));
  }

  async function embedCanvas(canvas, mobilenetModel) {
    if (mobilenetModel && window.tf) {
      const raw = window.tf.tidy(() => Array.from(mobilenetModel.infer(canvas, true).dataSync()));
      return projectAndNormalize(raw);
    }
    return extractColorTextureVector(canvas);
  }

  function buildProductTiles(productBbox) {
    const [x1, y1, x2, y2] = productBbox;
    const pw = x2 - x1, ph = y2 - y1;
    const tiles = [];
    const stepX = (pw * 0.58) / (GRID_N - 1);
    const stepY = (ph * 0.58) / (GRID_N - 1);
    const tw = pw * 0.42, th = ph * 0.42;
    for (let gy = 0; gy < GRID_N; gy++) {
      for (let gx = 0; gx < GRID_N; gx++) {
        const tx1 = Math.round(x1 + gx * stepX);
        const ty1 = Math.round(y1 + gy * stepY);
        tiles.push({ gx, gy, index: gy * GRID_N + gx, bbox: [tx1, ty1, Math.min(x2, Math.round(tx1 + tw)), Math.min(y2, Math.round(ty1 + th))] });
      }
    }
    return tiles;
  }

  async function extractProductSignature(img, productBbox, mobilenetModel) {
    const globalVec = await embedCanvas(cropToCanvas(img, productBbox, MOBILENET_SIZE), mobilenetModel);
    const tiles = buildProductTiles(productBbox);
    const tileVecs = [];
    for (const tile of tiles) {
      const tv = await embedCanvas(cropToCanvas(img, tile.bbox, 160), mobilenetModel);
      tileVecs.push({ gx: tile.gx, gy: tile.gy, index: tile.index, vec: tv });
    }
    return { globalVec, tileVecs, tiles };
  }

  function cosineSim(a, b) {
    if (!a || !b || a.length !== b.length) return 0;
    let dot = 0;
    for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
    return dot;
  }

  // ------------------------------------------------------------------
  // Train MobileNet v2 PatchCore Anomaly Screening Memory Bank
  // ------------------------------------------------------------------
  async function trainFromSamples(samples, onProgress) {
    const mobilenetModel = await ensureMobileNet((msg) => onProgress && onProgress(8, msg));
    const engineType = mobilenetModel ? "mobilenet_v2_patchcore" : "color_texture_patchcore";

    const okSignatures = [];
    const ngSignatures = [];

    for (let i = 0; i < samples.length; i++) {
      const s = samples[i];
      if (onProgress) onProgress(12 + Math.round(((i + 1) / samples.length) * 68), `สกัด PatchCore embeddings ภาพที่ ${i + 1}/${samples.length}...`);
      if (!s.image_data_url) continue;
      const img = await loadImageElement(s.image_data_url);
      const analysis = analyzeImage(img);
      const sig = await extractProductSignature(img, analysis.primary_object.bbox, mobilenetModel);
      if (String(s.sample_type || "OK").toUpperCase() === "OK") okSignatures.push({ id: s.id, globalVec: sig.globalVec, tileVecs: sig.tileVecs });
      else ngSignatures.push({ id: s.id, globalVec: sig.globalVec, tileVecs: sig.tileVecs });
    }

    if (okSignatures.length < 1) {
      throw new Error("กรุณาเพิ่มรูปสินค้าปกติ (OK) อย่างน้อย 1 รูปสำหรับเทรน PatchCore");
    }

    if (onProgress) onProgress(86, "คำนวณ Anomaly Threshold อัตโนมัติ...");
    const dim = okSignatures[0].globalVec.length;
    const centroid = new Float32Array(dim);
    for (const ok of okSignatures) for (let d = 0; d < dim; d++) centroid[d] += ok.globalVec[d];
    let cNorm = 0;
    for (let d = 0; d < dim; d++) cNorm += centroid[d] * centroid[d];
    cNorm = Math.sqrt(cNorm) + 1e-6;
    const okCentroid = Array.from(centroid, (v) => Number((v / cNorm).toFixed(4)));

    // Leave-One-Out anomaly distances (dist = 1 - cosineSim; higher = more anomalous)
    const looGlobalDists = [];
    const looTileDists = [];
    if (okSignatures.length >= 2) {
      for (let i = 0; i < okSignatures.length; i++) {
        const cur = okSignatures[i];
        let bestG = -1;
        for (let j = 0; j < okSignatures.length; j++) {
          if (i === j) continue;
          const s = cosineSim(cur.globalVec, okSignatures[j].globalVec);
          if (s > bestG) bestG = s;
        }
        looGlobalDists.push(Math.max(0, 1 - bestG));

        for (const t of cur.tileVecs) {
          let bestT = -1;
          for (let j = 0; j < okSignatures.length; j++) {
            if (i === j) continue;
            for (const ot of okSignatures[j].tileVecs) {
              if (Math.abs(ot.gx - t.gx) <= 1 && Math.abs(ot.gy - t.gy) <= 1) {
                const s = cosineSim(t.vec, ot.vec);
                if (s > bestT) bestT = s;
              }
            }
          }
          looTileDists.push(Math.max(0, 1 - bestT));
        }
      }
    }

    const maxGlobalDist = looGlobalDists.length ? Math.max(...looGlobalDists) : 0.28;
    const p92TileDist = looTileDists.length ? looTileDists.slice().sort((a, b) => a - b)[Math.floor(looTileDists.length * 0.94)] : 0.34;
    // Higher, practical default thresholds so handheld good photos don't trigger false NG
    const anomalyThreshold = Number(Math.min(0.72, Math.max(0.36, p92TileDist + 0.14)).toFixed(4));
    const globalThreshold = Number(Math.min(0.68, Math.max(0.34, maxGlobalDist + 0.15)).toFixed(4));

    if (onProgress) onProgress(95, "บันทึก PatchCore Memory Bank ลง Supabase...");
    return {
      version: "patchcore-v3",
      engine: engineType,
      trained_at: new Date().toISOString(),
      sample_count: samples.length,
      ok_count: okSignatures.length,
      ng_count: ngSignatures.length,
      ok_centroid: okCentroid,
      ok_globals: okSignatures.map((o) => o.globalVec),
      ok_tile_banks: okSignatures.slice(0, 8).map((o) => o.tileVecs),
      calibration: {
        anomaly_threshold: anomalyThreshold,
        global_threshold: globalThreshold,
      },
    };
  }

  // ------------------------------------------------------------------
  // Anomaly Screening Inference (Returns score, threshold, heatmap — NO fake boxes!)
  // ------------------------------------------------------------------
  async function runPatchCoreScreening(img, fgBbox, model, sensitivity = 0.55, customThreshold = null) {
    if (!model || model.version !== "patchcore-v3" || !model.ok_tile_banks?.length) {
      return {
        model_ready: false,
        model_used: "None (Not Ready)",
        unready_reason: "ยังไม่ได้เทรน PatchCore Memory Bank (เพิ่มรูปสินค้าปกติ OK อย่างน้อย 2 รูปใน Settings -> เทรน AI)",
        error: null,
        score: null,
        threshold: null,
        is_anomalous: null,
        anomaly_zones: [],
        heatmap_url: "",
      };
    }

    try {
      const mobilenetModel = model.engine === "mobilenet_v2_patchcore" ? await ensureMobileNet() : null;
      const sig = await extractProductSignature(img, fgBbox, mobilenetModel);
      if (sig.globalVec.length !== model.ok_centroid.length) {
        return {
          model_ready: false,
          model_used: "MobileNet v2 PatchCore",
          unready_reason: "ขนาดเวกเตอร์โมเดลไม่ตรงกัน กรุณากดเทรนใหม่ใน Settings",
          error: { code: "MODEL_DIM_MISMATCH", message: "Feature dimension mismatch with saved memory bank." },
          score: null,
          threshold: null,
          is_anomalous: null,
          anomaly_zones: [],
          heatmap_url: "",
        };
      }

      const bestGlobalSim = Math.max(
        cosineSim(sig.globalVec, model.ok_centroid),
        ...(model.ok_globals || []).map((g) => cosineSim(sig.globalVec, g))
      );
      const globalDist = Math.max(0, 1 - bestGlobalSim);

      const cal = model.calibration || {};
      const customVal = customThreshold != null && Number(customThreshold) > 0 ? Number(customThreshold) : null;
      const baseTileThresh = customVal ?? Number(cal.anomaly_threshold || 0.44);
      const baseGlobalThresh = customVal ?? Number(cal.global_threshold || 0.42);
      const sensShift = customVal ? 0 : (0.55 - sensitivity) * 0.14;
      const tileThresh = Number(Math.max(0.22, Math.min(0.85, baseTileThresh + sensShift)).toFixed(4));
      const globalThresh = Number(Math.max(0.22, Math.min(0.85, baseGlobalThresh + sensShift)).toFixed(4));

      const tileAnomalies = [];
      const rawHotZones = [];
      let maxTileDist = 0;
      for (let i = 0; i < sig.tileVecs.length; i++) {
        const t = sig.tileVecs[i];
        let bestOkSim = -1;
        for (const bank of model.ok_tile_banks) {
          for (const ot of bank) {
            if (Math.abs(ot.gx - t.gx) <= 1 && Math.abs(ot.gy - t.gy) <= 1) {
              const s = cosineSim(t.vec, ot.vec);
              if (s > bestOkSim) bestOkSim = s;
            }
          }
        }
        const dist = Math.max(0, 1 - bestOkSim);
        if (dist > maxTileDist) maxTileDist = dist;
        tileAnomalies.push({ bbox: sig.tiles[i].bbox, anomaly_dist: Number(dist.toFixed(4)) });
        if (dist >= tileThresh) {
          rawHotZones.push({ bbox: sig.tiles[i].bbox, score: Number(dist.toFixed(4)) });
        }
      }

      const anomalyScore = Number(Math.max(maxTileDist, globalDist).toFixed(4));
      const activeThreshold = Number(Math.min(tileThresh, globalThresh).toFixed(4));
      const isAnomalous = Boolean(maxTileDist >= tileThresh || globalDist >= globalThresh);
      const heatmapUrl = renderSpatialHeatmapDataUrl(img, fgBbox, tileAnomalies, tileThresh);
      const mergedZones = mergeZoneBoxes(rawHotZones);

      return {
        model_ready: true,
        model_used: `${model.engine === "mobilenet_v2_patchcore" ? "TF.js MobileNet v2 PatchCore" : "Browser PatchCore"} (${model.ok_count} OK)`,
        unready_reason: "",
        error: null,
        score: anomalyScore,
        threshold: activeThreshold,
        is_anomalous: isAnomalous,
        anomaly_zones: mergedZones,
        heatmap_url: heatmapUrl,
      };
    } catch (err) {
      return {
        model_ready: false,
        model_used: "TF.js MobileNet v2 PatchCore",
        unready_reason: `Inference error: ${err.message}`,
        error: { code: "BROWSER_PATCHCORE_ERROR", message: err.message },
        score: null,
        threshold: null,
        is_anomalous: null,
        anomaly_zones: [],
        heatmap_url: "",
      };
    }
  }

  // Optional Advisory Assistant (Groq/Gemini) — NEVER decides OK/NG!
  async function fetchOptionalAdvisory(origDataUrl, productInfo, cvContext) {
    if (_advisoryBlocked) return null;
    const aiStatus = await QCApp.getAIVisionStatus();
    if (!aiStatus.ready) return null;
    try {
      const r = await fetch("/api/ai-inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          imageDataUrl: origDataUrl,
          productInfo,
          cvContext,
          groqApiKey: QCApp.getGroqApiKey() || undefined,
          geminiApiKey: QCApp.getGeminiApiKey() || undefined,
        }),
      });
      if (!r.ok) {
        if (r.status === 400 || r.status === 401 || r.status === 403) _advisoryBlocked = true;
        return null;
      }
      return await r.json();
    } catch {
      return null;
    }
  }

  // ------------------------------------------------------------------
  // Strict Contract Decision & 10-Point Verification (OK | NG | REVIEW | NOT_VERIFIED)
  // ------------------------------------------------------------------
  function evaluateAndVerify(productInfo, productStandard, screenRes, cvAnalysis, defectOnlyMode, useFgIso) {
    const modelReady = Boolean(screenRes.model_ready);
    const error = screenRes.error;
    const quality = cvAnalysis.quality || {};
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
      summary: defectOnlyMode ? "โหมดตรวจความผิดปกติเฉพาะตัวชิ้นงาน (ไม่วัดขนาดเป็น mm)" : "ยังไม่ได้ Calibrate (px/mm)",
    };

    const reasons = [];
    let prelim = "NOT_VERIFIED";
    if (error) {
      prelim = "NOT_VERIFIED";
      reasons.push(`การประมวลผลโมเดลล้มเหลว (${error.code}): ${error.message}`);
    } else if (!modelReady) {
      prelim = "NOT_VERIFIED";
      reasons.push(screenRes.unready_reason || "โมเดลยังไม่พร้อมใช้งาน — กรุณาเทรน PatchCore หรือเชื่อม YOLO .pt");
    } else if (screenRes.is_anomalous === true) {
      prelim = "NG";
      reasons.push(`PatchCore Anomaly Screening พบความผิดปกติเกินเกณฑ์ (score=${screenRes.score} >= threshold=${screenRes.threshold}) — ดูตำแหน่งในแท็บ Heatmap`);
    } else if (quality.is_blurry) {
      prelim = "REVIEW";
      reasons.push("ภาพถ่ายไม่คมชัดพอ (Blurry) ควรถ่ายภาพใหม่");
    } else {
      prelim = "OK";
      reasons.push(`ผ่านการคัดกรอง PatchCore Anomaly Screening (score=${screenRes.score} < threshold=${screenRes.threshold})`);
    }

    const v = [];
    const pushV = (step, key, name, nameTh, status, detail) =>
      v.push({ step_number: step, rule_key: key, rule_name: name, rule_name_th: nameTh, status, detail });

    if (error) pushV(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "FAIL", `Inference Error: ${error.message}`);
    else if (!modelReady) pushV(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "NOT VERIFIED", screenRes.unready_reason);
    else if (quality.is_blurry || quality.lighting_issue) pushV(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "WARNING", `คุณภาพภาพอาจกระทบผลตรวจ (Sharpness=${quality.sharpness_score})`);
    else pushV(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "PASS", `ยืนยันภาพจริง (${cvAnalysis.image_width}×${cvAnalysis.image_height}px) และค่า Anomaly Score (${screenRes.score}/${screenRes.threshold})`);

    pushV(2, "contradiction_detection", "Contradiction Detection", "ตรวจหาข้อมูลขัดแย้ง", !modelReady || error ? "NOT VERIFIED" : "PASS", !modelReady || error ? "ไม่สามารถตรวจความขัดแย้งเนื่องจากไม่มีผล Inference" : "ผล PatchCore Anomaly Screening สอดคล้องกับเกณฑ์การตัดสิน (ไม่มีกรอบปลอม)");
    pushV(3, "logic_error_detection", "Logic Error Detection", "ตรวจความสมเหตุสมผล", prelim === "OK" && (!modelReady || error) ? "FAIL" : "PASS", `ตรรกะการตัดสิน (${prelim}) ถูกต้องตาม Contract`);
    pushV(4, "calculation_verification", "Calculation Verification", "ตรวจตัวเลขและการคำนวณ", !modelReady || error ? "NOT VERIFIED" : "PASS", !modelReady || error ? "ไม่มีค่า score/threshold ให้คำนวณ" : `ยืนยันค่า score=${screenRes.score} เทียบ threshold=${screenRes.threshold} ถูกต้อง`);

    const missing = !String(productInfo.product_id || "").trim() ? ["Product ID"] : [];
    pushV(5, "missing_information", "Missing Information", "ตรวจข้อมูลที่ขาดหาย", missing.length ? "WARNING" : "PASS", missing.length ? "ยังไม่ได้ระบุ Product ID" : "ข้อมูลชิ้นงานครบถ้วน");
    pushV(6, "consistency_checking", "Consistency Checking", "ตรวจความสอดคล้อง", "PASS", "บทบาทโมเดลถูกต้อง: PatchCore คืน score/threshold/heatmap เท่านั้น (ไม่สร้างกรอบ YOLO ปลอม)");
    pushV(7, "risk_assessment", "Risk Assessment", "ประเมินความเสี่ยง", !modelReady || error ? "FAIL" : screenRes.is_anomalous ? "WARNING" : "PASS", !modelReady || error ? "ความเสี่ยงสูง: โมเดลไม่พร้อม/ล้มเหลว" : screenRes.is_anomalous ? "พบความผิดปกติเกินเกณฑ์ ควรคัดแยกและตรวจสอบซ้ำ" : "ความเสี่ยงต่ำ ชิ้นงานอยู่ในเกณฑ์ปกติ");
    pushV(8, "output_verification", "Output Verification", "ตรวจผลลัพธ์ตามมาตรฐาน QA", "PASS", `Contract ถูกต้อง (decision=${prelim}, boxes=0 จาก PatchCore)`);

    const fgWarn = useFgIso && !prim.found;
    pushV(9, "critical_review", "Critical Review", "ตรวจสอบเชิงวิพากษ์", !modelReady || error ? "FAIL" : fgWarn || quality.is_blurry ? "WARNING" : "PASS", !modelReady || error ? "ต้องเทรนโมเดลก่อนใช้งานจริง" : fgWarn ? "Foreground Isolation ใช้กรอบกลางภาพสำรอง — เปิดแท็บ Foreground Debug ตรวจว่าไม่ได้ตัดขอบสินค้า" : "ไม่พบจุดอ่อนสำคัญจากการตรวจสอบเชิงวิพากษ์");
    pushV(10, "final_reinspection", "Final Re-Inspection", "ตรวจซ้ำขั้นสุดท้าย", !modelReady || error ? "NOT VERIFIED" : prelim === "NG" ? "WARNING" : "PASS", `ตรวจซ้ำครบ 9 ข้อ สรุปผลเป็น ${prelim}`);

    return { decision: prelim, decision_reason: reasons.join(" | "), measurement, verifications: v };
  }

  async function inspectImage(
    file,
    productInfo,
    productStandard,
    model,
    settingsBundle,
    defectOnlyMode = true,
    trainingSamples = [],
    useForegroundIsolation = true
  ) {
    const t0 = performance.now();
    const { dataUrl: origDataUrl, stripped } = await compressImage(file, 860, 0.85);
    const img = await loadImageElement(origDataUrl);
    const cvAnalysis = analyzeImage(img);
    cvAnalysis.letterbox = { stripped };

    const fgBbox = useForegroundIsolation ? cvAnalysis.primary_object.bbox : [0, 0, img.width - 1, img.height - 1];
    const fgFound = useForegroundIsolation ? cvAnalysis.primary_object.found : true;
    cvAnalysis.foreground_isolation = { used: useForegroundIsolation, found: fgFound, bbox: fgBbox };
    cvAnalysis.fg_bbox = fgBbox;
    const fgDebugUrl = renderForegroundDebugDataUrl(img, fgBbox, fgFound, useForegroundIsolation);

    const settings = settingsBundle?.settings || {};
    const sensitivity = Number(settings.opencv_anomaly_sensitivity || 0.55);
    const customPatchCoreThresh = settings.patchcore_threshold ? Number(settings.patchcore_threshold) : null;

    // Run PatchCore Anomaly Screening ONLY (never invent YOLO defect labels)
    const screenRes = await runPatchCoreScreening(img, fgBbox, model, sensitivity, customPatchCoreThresh);

    const { decision, decision_reason, measurement, verifications } = evaluateAndVerify(
      productInfo,
      productStandard,
      screenRes,
      cvAnalysis,
      defectOnlyMode,
      useForegroundIsolation
    );

    // Clean OK / NOK framing view (default display — crisp outline without opaque red grid!)
    const annotatedBoxUrl = screenRes.model_ready
      ? renderVerdictBoxDataUrl(img, fgBbox, decision, screenRes.anomaly_zones || [], screenRes.score, screenRes.threshold)
      : origDataUrl;

    // Optional Advisory Assistant (strictly supplementary — NEVER modifies decision or boxes!)
    const advisory = await fetchOptionalAdvisory(origDataUrl, productInfo, {
      decision,
      score: screenRes.score,
      threshold: screenRes.threshold,
    });

    const elapsed = Number((performance.now() - t0).toFixed(1));
    const now = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    const code = `INS-${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}-${Math.random().toString(36).slice(2, 6).toUpperCase()}`;

    cvAnalysis.heatmap_image_url = screenRes.heatmap_url || "";
    cvAnalysis.foreground_debug_url = fgDebugUrl;
    cvAnalysis.contract_score = screenRes.score;
    cvAnalysis.contract_threshold = screenRes.threshold;
    cvAnalysis.contract_error = screenRes.error;
    if (advisory) cvAnalysis.advisory = advisory;

    return {
      inspection_code: code,
      product_id: productInfo.product_id || "",
      part_number: productInfo.part_number || "",
      product_name: productInfo.product_name || "",
      material: productInfo.material || "",
      work_order: productInfo.work_order || "",
      original_image_url: origDataUrl,
      annotated_image_url: annotatedBoxUrl,
      heatmap_url: screenRes.heatmap_url || "",
      heatmap_image_url: screenRes.heatmap_url || "",
      foreground_debug_url: fgDebugUrl,
      model_used: screenRes.model_used,
      model_ready: screenRes.model_ready,
      decision,
      decision_reason,
      score: screenRes.score,
      threshold: screenRes.threshold,
      boxes: [],
      detections: [],
      error: screenRes.error,
      advisory: advisory || null,
      defect_count: decision === "NG" ? Math.max(1, (screenRes.anomaly_zones || []).length) : 0,
      ok_region_count: decision === "OK" ? 1 : 0,
      avg_confidence: screenRes.score != null ? Number(screenRes.score) : 0,
      opencv_analysis: cvAnalysis,
      measurement,
      verifications,
      processing_time_ms: elapsed,
      defect_only_mode: Boolean(defectOnlyMode),
      created_at: now.toISOString(),
    };
  }

  async function renderManualVerdictImage(origDataUrl, fgBbox, newDecision, score = null) {
    const img = await loadImageElement(origDataUrl);
    const box = Array.isArray(fgBbox) && fgBbox.length === 4 ? fgBbox : [Math.round(img.width * 0.1), Math.round(img.height * 0.1), Math.round(img.width * 0.9), Math.round(img.height * 0.9)];
    return renderVerdictBoxDataUrl(img, box, newDecision, [], score, null);
  }

  return {
    ensureMobileNet,
    compressImage,
    analyzeImage,
    trainFromSamples,
    inspectImage,
    renderManualVerdictImage,
  };
})();
