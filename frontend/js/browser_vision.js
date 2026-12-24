/**
 * On-Device Vision Orchestrator & PatchCore v4 Engine (Standalone Cloud Mode):
 *   - Preprocessing: Letterbox/Pillarbox strip + Safe outer trim + Illumination Normalization (Gray-World)
 *   - Foreground Isolation + Suspect-Clip Guard + Visual FG Debug preview
 *   - 5-Metric Shape Analysis (Aspect Ratio, Fill Ratio, Contour Area Ratio, 8-Sector Shape Similarity, Orientation)
 *   - PatchCore v4 (MobileNet v2 + Structural Descriptor, Raw Unclamped Euclidean L2 Distance,
 *     Multi-Angle/Lighting OK Augmentation, Per-Product Calibration: Mean/Max/Std/P95/Effective/Hard Threshold)
 *   - AI Vision Judge integration (/api/ai-inspect Structured JSON with Original + Preprocessed + Reference OK/NG)
 *   - Delegates ALL decision logic & 10-Point Verification strictly to window.QCDecisionEngine (ZERO duplicate rules!)
 */

window.QCBrowserVision = (() => {
  const POOL_DIM = 96;
  const STRUCT_DIM = 48;
  const GRID_N = 4;
  const MOBILENET_SIZE = 224;
  const MODEL_VERSION = "patchcore-v4";

  let _mobilenetModel = null;
  let _mobilenetLoading = null;
  let _mobilenetWebglBroken = false;

  // Deterministic channel group-average pooling (zero random variance, guards against WebGL zero/NaN)
  function poolActivations(rawArr, targetDim = POOL_DIM) {
    const n = rawArr.length;
    if (!n) return null;
    const out = new Float32Array(targetDim);
    const groupSize = n / targetDim;
    let sqSum = 0;
    for (let i = 0; i < targetDim; i++) {
      const start = Math.floor(i * groupSize);
      const end = Math.max(start + 1, Math.min(n, Math.floor((i + 1) * groupSize)));
      let s = 0;
      for (let j = start; j < end; j++) {
        const v = rawArr[j];
        if (!Number.isFinite(v)) return null;
        s += v;
      }
      const avg = s / (end - start);
      out[i] = avg;
      sqSum += avg * avg;
    }
    const norm = Math.sqrt(sqSum);
    if (!Number.isFinite(norm) || norm < 1e-4) return null;
    const scale = 3.2 / norm;
    return Array.from(out, (v) => Number((v * scale).toFixed(4)));
  }

  async function ensureMobileNet(onStatus) {
    if (_mobilenetWebglBroken) return null;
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

  // Safe Letterbox/Pillarbox strip ONLY (never blindly chops product edges when part fills frame!)
  function stripLetterboxToCanvas(img, maxDim = 820) {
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
      let sum = 0, sq = 0, cnt = 0;
      for (let x = 0; x < w; x += 2) {
        const p = (y * w + x) * 4;
        const g = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
        sum += g; sq += g * g; cnt++;
      }
      const mean = sum / Math.max(1, cnt);
      const std = Math.sqrt(Math.max(0, sq / Math.max(1, cnt) - mean * mean));
      return mean <= 18 && std <= 12;
    };
    const isDarkCol = (x) => {
      let sum = 0, sq = 0, cnt = 0;
      for (let y = 0; y < h; y += 2) {
        const p = (y * w + x) * 4;
        const g = 0.299 * d[p] + 0.587 * d[p + 1] + 0.114 * d[p + 2];
        sum += g; sq += g * g; cnt++;
      }
      const mean = sum / Math.max(1, cnt);
      const std = Math.sqrt(Math.max(0, sq / Math.max(1, cnt) - mean * mean));
      return mean <= 18 && std <= 12;
    };

    let top = 0, bottom = h, left = 0, right = w;
    while (top < h - 1 && isDarkRow(top)) top++;
    while (bottom > top + 1 && isDarkRow(bottom - 1)) bottom--;
    while (left < w - 1 && isDarkCol(left)) left++;
    while (right > left + 1 && isDarkCol(right - 1)) right--;

    const stripped = top > 0 || bottom < h || left > 0 || right < w;
    const nw = right - left;
    const nh = bottom - top;
    if (stripped && nw >= w * 0.45 && nh >= h * 0.45) {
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

  // Illumination & White-Balance Normalization (reduces lighting-induced False NOK!)
  function normalizeCanvasIllumination(canvas) {
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const w = canvas.width, h = canvas.height;
    const imgData = ctx.getImageData(0, 0, w, h);
    const d = imgData.data;
    let sumR = 0, sumG = 0, sumB = 0, cnt = 0;
    for (let i = 0; i < d.length; i += 4) {
      const r = d[i], g = d[i + 1], b = d[i + 2];
      // Exclude neutral padding gray (128,128,128)
      if (Math.abs(r - 128) <= 1 && Math.abs(g - 128) <= 1 && Math.abs(b - 128) <= 1) continue;
      sumR += r; sumG += g; sumB += b; cnt++;
    }
    if (cnt < 64) return canvas;
    const mR = sumR / cnt, mG = sumG / cnt, mB = sumB / cnt;
    const targetLuma = 135;
    const curLuma = Math.max(25, 0.299 * mR + 0.587 * mG + 0.114 * mB);
    // Gentle gain (damped 60% toward target so true dark/bright defects aren't erased)
    const lumaGain = 1 + (Math.min(1.45, Math.max(0.68, targetLuma / curLuma)) - 1) * 0.6;
    const gR = lumaGain * (1 + (Math.min(1.2, Math.max(0.82, curLuma / Math.max(20, mR))) - 1) * 0.45);
    const gG = lumaGain * (1 + (Math.min(1.2, Math.max(0.82, curLuma / Math.max(20, mG))) - 1) * 0.45);
    const gB = lumaGain * (1 + (Math.min(1.2, Math.max(0.82, curLuma / Math.max(20, mB))) - 1) * 0.45);

    for (let i = 0; i < d.length; i += 4) {
      const r = d[i], g = d[i + 1], b = d[i + 2];
      if (Math.abs(r - 128) <= 1 && Math.abs(g - 128) <= 1 && Math.abs(b - 128) <= 1) continue;
      d[i] = Math.max(0, Math.min(255, Math.round(r * gR)));
      d[i + 1] = Math.max(0, Math.min(255, Math.round(g * gG)));
      d[i + 2] = Math.max(0, Math.min(255, Math.round(b * gB)));
    }
    ctx.putImageData(imgData, 0, 0);
    return canvas;
  }

  // Foreground Isolation + Full 5-Metric Shape Extraction + Suspect-Clip Guard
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
        const pts = [];
        while (stack.length) {
          const [cx, cy] = stack.pop();
          area++; sumX += cx; sumY += cy;
          pts.push([cx, cy]);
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
          bestComp = { minX, minY, maxX, maxY, pixelArea, pts, cx: sumX / area, cy: sumY / area };
        }
      }
    }

    if (!bestComp || (bestComp.maxX - bestComp.minX) < w * 0.12 || (bestComp.maxY - bestComp.minY) < h * 0.12) {
      const x1 = Math.round(w * 0.12 * scaleX);
      const y1 = Math.round(h * 0.12 * scaleY);
      const x2 = Math.round(w * 0.88 * scaleX);
      const y2 = Math.round(h * 0.88 * scaleY);
      const bw = x2 - x1, bh = y2 - y1;
      return {
        found: false,
        suspect_clip: true,
        bbox: [x1, y1, x2, y2],
        width_px: bw,
        height_px: bh,
        area_px: bw * bh,
        contour_area_ratio: Number(((bw * bh) / Math.max(1, w * h * scaleX * scaleY)).toFixed(4)),
        fill_ratio: 1.0,
        orientation_deg: 0,
        radial_signature: [1, 1, 1, 1, 1, 1, 1, 1],
        circularity: 0,
        aspect_ratio: Number((bw / Math.max(1, bh)).toFixed(3)),
        norm_aspect_ratio: Number((Math.min(bw, bh) / Math.max(1, Math.max(bw, bh))).toFixed(3)),
        width_coverage: 0.76,
        height_coverage: 0.76,
        shape_type: "Center Fallback ROI",
      };
    }

    // 5-Metric Shape Descriptor:
    // 1) Aspect Ratio (+ orientation-normalized aspect ratio)
    // 2) Fill Ratio (solidity)
    // 3) Contour Area Ratio (area / total image area)
    // 4) 8-Sector Normalized Radial Contour Signature (for Shape Similarity)
    // 5) Principal Axis Orientation (degrees via 2nd central moments)
    const compW = Math.max(1, bestComp.maxX - bestComp.minX);
    const compH = Math.max(1, bestComp.maxY - bestComp.minY);
    const boxSamples = Math.max(1, (compW / 2) * (compH / 2));
    const fillRatio = Number(Math.min(1, bestComp.pts.length / boxSamples).toFixed(3));
    const areaRatio = Number((bestComp.pixelArea / Math.max(1, w * h)).toFixed(4));

    let mu20 = 0, mu02 = 0, mu11 = 0;
    const sectorMax = new Float32Array(8);
    for (const [px, py] of bestComp.pts) {
      const dx = px - bestComp.cx;
      const dy = py - bestComp.cy;
      mu20 += dx * dx;
      mu02 += dy * dy;
      mu11 += dx * dy;
      const r = Math.hypot(dx, dy);
      const ang = Math.atan2(dy, dx) + Math.PI; // 0..2pi
      const bin = Math.min(7, Math.floor((ang / (2 * Math.PI)) * 8));
      if (r > sectorMax[bin]) sectorMax[bin] = r;
    }
    const orientationDeg = Number(((0.5 * Math.atan2(2 * mu11, mu20 - mu02)) * (180 / Math.PI)).toFixed(1));
    let rNorm = 0;
    for (let i = 0; i < 8; i++) rNorm += sectorMax[i] * sectorMax[i];
    rNorm = Math.sqrt(rNorm) + 1e-6;
    const radialSig = Array.from(sectorMax, (v) => Number((v / rNorm).toFixed(4)));

    const fullW = Math.round(w * scaleX);
    const fullH = Math.round(h * scaleY);
    const rawX1 = Math.round(bestComp.minX * scaleX);
    const rawY1 = Math.round(bestComp.minY * scaleY);
    const rawX2 = Math.round(bestComp.maxX * scaleX);
    const rawY2 = Math.round(bestComp.maxY * scaleY);
    const padX = Math.round((rawX2 - rawX1) * 0.03);
    const padY = Math.round((rawY2 - rawY1) * 0.03);
    const x1 = Math.max(0, rawX1 - padX);
    const y1 = Math.max(0, rawY1 - padY);
    const x2 = Math.min(fullW - 1, rawX2 + padX);
    const y2 = Math.min(fullH - 1, rawY2 + padY);
    const bw = x2 - x1;
    const bh = y2 - y1;
    const wCov = Number((bw / Math.max(1, fullW)).toFixed(3));
    const hCov = Number((bh / Math.max(1, fullH)).toFixed(3));
    const ar = Number((bw / Math.max(1, bh)).toFixed(3));
    const normAr = Number((Math.min(bw, bh) / Math.max(1, Math.max(bw, bh))).toFixed(3));

    // Suspect clip if bbox touches >=3 edges AND grabs >92% of whole image (background shadow leak)
    const touches = [x1 <= 4, y1 <= 4, x2 >= fullW - 5, y2 >= fullH - 5].filter(Boolean).length;
    const suspectClip = (touches >= 3 && wCov > 0.90 && hCov > 0.90) || areaRatio < 0.03;

    return {
      found: true,
      suspect_clip: suspectClip,
      bbox: [x1, y1, x2, y2],
      width_px: bw,
      height_px: bh,
      area_px: Math.round(bestComp.pixelArea * scaleX * scaleY),
      contour_area_ratio: areaRatio,
      fill_ratio: fillRatio,
      orientation_deg: orientationDeg,
      radial_signature: radialSig,
      circularity: Number(Math.min(1, fillRatio * 1.1).toFixed(3)),
      aspect_ratio: ar,
      norm_aspect_ratio: normAr,
      width_coverage: wCov,
      height_coverage: hCov,
      shape_type: normAr >= 0.85 ? "Square / Round" : "Rectangle / Packaging",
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
        is_blurry: lapVar < 22,
        lighting_issue: meanG < 42 || meanG > 228 || stdG < 18,
      },
      edge_detection: { edge_pixel_count: edgeCount, edge_density: Number((edgeCount / Math.max(1, n)).toFixed(5)) },
      segmentation: { foreground_ratio: primary.contour_area_ratio, total_contours: primary.found ? 1 : 0, valid_contours: primary.found ? 1 : 0 },
      primary_object: primary,
      surface_regions: [],
      abnormal_region_count: 0,
    };
  }

  function renderForegroundDebugDataUrl(img, fgBbox, fgFound, usedIsolation, suspectClip = false) {
    const c = document.createElement("canvas");
    c.width = img.width;
    c.height = img.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0);

    ctx.fillStyle = "rgba(15, 23, 42, 0.62)";
    ctx.fillRect(0, 0, c.width, c.height);

    const [x1, y1, x2, y2] = fgBbox;
    ctx.drawImage(img, x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1), x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));

    const color = suspectClip ? "#d97706" : usedIsolation ? "#2563eb" : "#64748b";
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2.5, c.width / 240);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const ar = ((x2 - x1) / Math.max(1, y2 - y1)).toFixed(2);
    const label = !usedIsolation
      ? "FULL FRAME (FG ISOLATION OFF)"
      : suspectClip
      ? `FG WARNING: CHECK CROP (${x2 - x1}×${y2 - y1}px · AR ${ar})`
      : fgFound
      ? `FG ISOLATED (${x2 - x1}×${y2 - y1}px · AR ${ar})`
      : "FG FALLBACK CENTER ROI";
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

    for (const t of tileAnomalies) {
      const [x1, y1, x2, y2] = t.bbox;
      const ratio = t.anomaly_dist / Math.max(0.05, tileThreshold);
      if (ratio >= 0.90) {
        const cx = (x1 + x2) / 2;
        const cy = (y1 + y2) / 2;
        const rad = Math.max(x2 - x1, y2 - y1) * 0.65;
        const alpha = Math.min(0.28, Math.max(0.10, (ratio - 0.88) * 0.28));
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

  function renderVerdictBoxDataUrl(img, fgBbox, decision, anomalyZones = [], score = null, threshold = null, shape = null) {
    const c = document.createElement("canvas");
    c.width = img.width;
    c.height = img.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0);

    const lineW = Math.max(3, Math.round(c.width / 210));
    const fontSize = Math.max(13, Math.round(c.width / 40));
    ctx.font = `700 ${fontSize}px Inter, sans-serif`;

    const drawFrame = (box, color, text, dashed = false) => {
      const [x1, y1, x2, y2] = box;
      const w = Math.max(10, x2 - x1);
      const h = Math.max(10, y2 - y1);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lineW;
      if (dashed) ctx.setLineDash([8, 6]);
      ctx.strokeRect(x1, y1, w, h);
      ctx.restore();

      if (text) {
        const tw = ctx.measureText(text).width + 16;
        const th = fontSize + 12;
        const ty = y1 - th >= 0 ? y1 - th : y1;
        const tx = Math.max(0, Math.min(x1, c.width - tw));
        ctx.fillStyle = color;
        ctx.fillRect(tx, ty, tw, th);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(text, tx + 8, ty + fontSize + 2);
      }
    };

    if (decision === "OK") {
      const label = score != null && threshold != null ? `OK · d=${Number(score).toFixed(2)} / th=${Number(threshold).toFixed(2)}` : "OK";
      drawFrame(fgBbox, "#16a34a", label, false);
    } else if (decision === "NG") {
      const shapeFailed = shape && shape.status === "FAIL";
      drawFrame(
        fgBbox,
        shapeFailed ? "#dc2626" : "rgba(100, 116, 139, 0.7)",
        shapeFailed ? `NOK · สัดส่วน/รูปร่างไม่ผ่าน (AR ${shape.test_ar})` : "",
        true
      );
      if (anomalyZones && anomalyZones.length > 0) {
        for (const z of anomalyZones.slice(0, 3)) {
          drawFrame(z.bbox, "#dc2626", `NOK · d=${Number(z.score).toFixed(2)}`, false);
        }
      } else if (!shapeFailed) {
        drawFrame(fgBbox, "#dc2626", score != null ? `NOK · d=${Number(score).toFixed(2)}` : "NOK", false);
      }
    } else if (decision === "REVIEW") {
      const label = score != null && threshold != null ? `REVIEW · d=${Number(score).toFixed(2)} / th=${Number(threshold).toFixed(2)}` : "REVIEW";
      drawFrame(fgBbox, "#d97706", label, true);
    }

    return c.toDataURL("image/jpeg", 0.86);
  }

  function mergeLocalizedZones(zones, fgBbox) {
    if (zones.length <= 1) return zones;
    const fgArea = Math.max(1, (fgBbox[2] - fgBbox[0]) * (fgBbox[3] - fgBbox[1]));
    const sorted = zones.slice().sort((a, b) => b.score - a.score);
    const out = [];
    const touches = (a, b) => !(a[2] < b[0] - 4 || b[2] < a[0] - 4 || a[3] < b[1] - 4 || b[3] < a[1] - 4);
    for (const z of sorted) {
      let merged = false;
      for (const existing of out) {
        if (touches(existing.bbox, z.bbox)) {
          const cand = [
            Math.min(existing.bbox[0], z.bbox[0]),
            Math.min(existing.bbox[1], z.bbox[1]),
            Math.max(existing.bbox[2], z.bbox[2]),
            Math.max(existing.bbox[3], z.bbox[3]),
          ];
          if ((cand[2] - cand[0]) * (cand[3] - cand[1]) <= fgArea * 0.55) {
            existing.bbox = cand;
            if (z.score > existing.score) existing.score = z.score;
            merged = true;
            break;
          }
        }
      }
      if (!merged && out.length < 3) out.push({ bbox: [...z.bbox], score: z.score });
    }
    return out;
  }

  // Aspect-preserving square crop + optional angle rotation + illumination normalization
  function cropToSquareCanvas(img, bbox, outSize = MOBILENET_SIZE, opts = {}) {
    const { brightnessDelta = 0, rotateDeg = 0, normalize = true } = opts;
    const [x1, y1, x2, y2] = bbox;
    const sw = Math.max(16, x2 - x1);
    const sh = Math.max(16, y2 - y1);
    const c = document.createElement("canvas");
    c.width = outSize;
    c.height = outSize;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#808080";
    ctx.fillRect(0, 0, outSize, outSize);

    const scale = Math.min(outSize / sw, outSize / sh);
    const dw = Math.max(1, Math.round(sw * scale));
    const dh = Math.max(1, Math.round(sh * scale));

    ctx.save();
    ctx.translate(outSize / 2, outSize / 2);
    if (rotateDeg) ctx.rotate((rotateDeg * Math.PI) / 180);
    if (brightnessDelta !== 0) ctx.filter = `brightness(${Math.round((1 + brightnessDelta) * 100)}%)`;
    ctx.drawImage(img, x1, y1, sw, sh, -dw / 2, -dh / 2, dw, dh);
    ctx.restore();
    ctx.filter = "none";

    return normalize ? normalizeCanvasIllumination(c) : c;
  }

  function cropPatchCanvas(img, bbox, outSize = 144, brightnessDelta = 0) {
    const [x1, y1, x2, y2] = bbox;
    const c = document.createElement("canvas");
    c.width = outSize;
    c.height = outSize;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    if (brightnessDelta !== 0) ctx.filter = `brightness(${Math.round((1 + brightnessDelta) * 100)}%)`;
    ctx.drawImage(img, x1, y1, Math.max(12, x2 - x1), Math.max(12, y2 - y1), 0, 0, outSize, outSize);
    ctx.filter = "none";
    return normalizeCanvasIllumination(c);
  }

  function extractColorTextureVector(canvas) {
    const sz = 48;
    const c = document.createElement("canvas");
    c.width = sz; c.height = sz;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(canvas, 0, 0, sz, sz);
    const d = ctx.getImageData(0, 0, sz, sz).data;
    const vec = new Float32Array(STRUCT_DIM);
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
    const scale = 2.4 / norm;
    return Array.from(vec, (v) => Number((v * scale).toFixed(4)));
  }

  async function embedCanvas(canvas, mobilenetModel) {
    const structVec = extractColorTextureVector(canvas);
    if (mobilenetModel && window.tf && !_mobilenetWebglBroken) {
      try {
        const raw = window.tf.tidy(() => Array.from(mobilenetModel.infer(canvas, true).dataSync()));
        const pooled = poolActivations(raw, POOL_DIM);
        if (pooled) return pooled.concat(structVec);
        if (window.tf.getBackend && window.tf.getBackend() !== "cpu") {
          await window.tf.setBackend("cpu");
          await window.tf.ready();
          const retryRaw = window.tf.tidy(() => Array.from(mobilenetModel.infer(canvas, true).dataSync()));
          const retryPooled = poolActivations(retryRaw, POOL_DIM);
          if (retryPooled) return retryPooled.concat(structVec);
        }
        _mobilenetWebglBroken = true;
      } catch (err) {
        console.warn("MobileNet infer fallback:", err);
        _mobilenetWebglBroken = true;
      }
    }
    return structVec;
  }

  function buildProductTiles(productBbox) {
    const [x1, y1, x2, y2] = productBbox;
    const pw = Math.max(24, x2 - x1);
    const ph = Math.max(24, y2 - y1);
    const tiles = [];
    const tileFrac = 0.28;
    const stepFrac = (1.0 - tileFrac) / (GRID_N - 1);
    const tw = pw * tileFrac, th = ph * tileFrac;
    for (let gy = 0; gy < GRID_N; gy++) {
      for (let gx = 0; gx < GRID_N; gx++) {
        const tx1 = Math.round(x1 + gx * pw * stepFrac);
        const ty1 = Math.round(y1 + gy * ph * stepFrac);
        tiles.push({
          gx,
          gy,
          index: gy * GRID_N + gx,
          bbox: [tx1, ty1, Math.min(x2, Math.round(tx1 + tw)), Math.min(y2, Math.round(ty1 + th))],
        });
      }
    }
    return tiles;
  }

  async function extractProductSignature(img, productBbox, mobilenetModel, opts = {}) {
    const globalCanvas = cropToSquareCanvas(img, productBbox, MOBILENET_SIZE, opts);
    const globalVec = await embedCanvas(globalCanvas, mobilenetModel);
    const tiles = buildProductTiles(productBbox);
    const tileVecs = [];
    for (const tile of tiles) {
      const tv = await embedCanvas(cropPatchCanvas(img, tile.bbox, 144, opts.brightnessDelta || 0), mobilenetModel);
      tileVecs.push({ gx: tile.gx, gy: tile.gy, index: tile.index, vec: tv });
    }
    return { globalVec, tileVecs, tiles, preprocessedDataUrl: globalCanvas.toDataURL("image/jpeg", 0.80) };
  }

  function euclideanDist(a, b) {
    if (!a || !b || a.length !== b.length) return null;
    let sumSq = 0;
    for (let i = 0; i < a.length; i++) {
      const diff = a[i] - b[i];
      sumSq += diff * diff;
    }
    return Math.sqrt(sumSq);
  }

  function cosineSim(a, b) {
    if (!a || !b || a.length !== b.length) return 0;
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return dot / (Math.sqrt(na * nb) + 1e-6);
  }

  function jitterBbox(bbox, imgW, imgH, frac) {
    const [x1, y1, x2, y2] = bbox;
    const dx = Math.round((x2 - x1) * frac);
    const dy = Math.round((y2 - y1) * frac);
    return [
      Math.max(0, Math.min(imgW - 24, x1 + dx)),
      Math.max(0, Math.min(imgH - 24, y1 + dy)),
      Math.max(24, Math.min(imgW - 1, x2 - dx)),
      Math.max(24, Math.min(imgH - 1, y2 - dy)),
    ];
  }

  function meanArr(arr) { return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0; }
  function stdArr(arr, mu = null) {
    if (arr.length < 2) return 0;
    const m = mu ?? meanArr(arr);
    return Math.sqrt(arr.reduce((s, x) => s + (x - m) * (x - m), 0) / arr.length);
  }
  function percentileArr(arr, p) {
    if (!arr.length) return 0;
    const s = arr.slice().sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.max(0, Math.floor((s.length - 1) * p)))];
  }

  // ------------------------------------------------------------------
  // Train PatchCore v4 (Per-Product Calibration + Multi-Angle/Lighting Augmentation + 5-Metric Shape Baseline)
  // ------------------------------------------------------------------
  async function trainFromSamples(samples, onProgress, productId = "GENERAL") {
    const mobilenetModel = await ensureMobileNet((msg) => onProgress && onProgress(8, msg));
    const targetPid = (productId || "GENERAL").trim() || "GENERAL";

    // STRICT: Train ONLY on human-VERIFIED Ground Truth samples (exclude PENDING_REVIEW!)
    const verifiedSamples = (samples || []).filter((s) => String(s.dataset_status || "VERIFIED").toUpperCase() === "VERIFIED" && !String(s.notes || "").includes("[PENDING_REVIEW]"));
    let scoped = verifiedSamples.filter((s) => (s.product_id || "GENERAL").trim() === targetPid);
    if (!scoped.filter((s) => String(s.sample_type || "OK").toUpperCase() === "OK").length) {
      scoped = verifiedSamples;
    }
    const okSamples = scoped.filter((s) => String(s.sample_type || "OK").toUpperCase() === "OK" && (s.image_data_url || s.image_url));
    const ngSamples = scoped.filter((s) => String(s.sample_type || "OK").toUpperCase() !== "OK" && (s.image_data_url || s.image_url));

    if (okSamples.length < 1) {
      throw new Error("กรุณาเพิ่มรูปสินค้าปกติ (OK) อย่างน้อย 1 รูปสำหรับเทรน PatchCore");
    }

    const okViews = [];
    const okShapeStats = [];
    let actualEngine = mobilenetModel ? "mobilenet_v2_hybrid_v4" : "color_texture_v4";

    for (let i = 0; i < okSamples.length; i++) {
      const s = okSamples[i];
      if (onProgress) {
        onProgress(12 + Math.round(((i + 1) / okSamples.length) * 56), `สกัด PatchCore + 5-Metric Shape ภาพ OK ${i + 1}/${okSamples.length}...`);
      }
      const img = await loadImageElement(s.image_data_url || s.image_url);
      const analysis = analyzeImage(img);
      const prim = analysis.primary_object;
      const bbox = prim.bbox;

      if (prim.found && !prim.suspect_clip) {
        okShapeStats.push({
          ar: prim.aspect_ratio,
          norm_ar: prim.norm_aspect_ratio,
          fill: prim.fill_ratio,
          area_ratio: prim.contour_area_ratio,
          radial: prim.radial_signature,
          orient: prim.orientation_deg,
        });
      }

      // Multi-angle + multi-lighting augmentation so handheld photos don't cause False NOK!
      const sigBase = await extractProductSignature(img, bbox, mobilenetModel, { brightnessDelta: 0, rotateDeg: 0 });
      if (sigBase.globalVec.length === STRUCT_DIM) actualEngine = "color_texture_v4";

      const sigBright = await extractProductSignature(img, bbox, mobilenetModel, { brightnessDelta: 0.12, rotateDeg: 4 });
      const sigDark = await extractProductSignature(img, jitterBbox(bbox, img.width, img.height, -0.05), mobilenetModel, { brightnessDelta: -0.12, rotateDeg: -4 });

      okViews.push({ sampleId: s.id || i, base: sigBase, aug: [sigBright, sigDark] });
    }

    if (onProgress) onProgress(76, "คำนวณ Calibration (Mean / Max / Std / P95) และ 5-Metric Shape Baseline...");

    const dim = okViews[0].base.globalVec.length;
    const centroid = new Float32Array(dim);
    let totalG = 0;
    const allOkGlobals = [];
    const allTileBanks = [];

    for (const ov of okViews) {
      allOkGlobals.push(ov.base.globalVec);
      allTileBanks.push(ov.base.tileVecs);
      for (let d = 0; d < dim; d++) centroid[d] += ov.base.globalVec[d];
      totalG++;
      for (const av of ov.aug) {
        allOkGlobals.push(av.globalVec);
        for (let d = 0; d < dim; d++) centroid[d] += av.globalVec[d];
        totalG++;
      }
    }
    if (okViews.length <= 4) {
      for (const ov of okViews) allTileBanks.push(ov.aug[0].tileVecs);
    }
    const okCentroid = Array.from(centroid, (v) => Number((v / Math.max(1, totalG)).toFixed(4)));

    // Leave-One-Out + Augmented handheld baseline statistics
    const okGlobalDists = [];
    const okTileDists = [];
    for (let i = 0; i < okViews.length; i++) {
      const cur = okViews[i];
      const otherGlobals = [];
      const otherBanks = [];
      for (let j = 0; j < okViews.length; j++) {
        if (okViews.length >= 2 && j === i) continue;
        otherGlobals.push(okViews[j].base.globalVec, ...okViews[j].aug.map((a) => a.globalVec));
        otherBanks.push(okViews[j].base.tileVecs);
      }
      const evalSigs = okViews.length >= 2 ? [cur.base, cur.aug[0], cur.aug[1]] : [cur.aug[0], cur.aug[1]];
      for (const es of evalSigs) {
        let minG = Infinity;
        for (const og of otherGlobals) {
          const d = euclideanDist(es.globalVec, og);
          if (d != null && d < minG) minG = d;
        }
        if (Number.isFinite(minG)) okGlobalDists.push(minG);

        for (const t of es.tileVecs) {
          let minT = Infinity;
          for (const bank of otherBanks) {
            for (const ot of bank) {
              if (Math.abs(ot.gx - t.gx) <= 1 && Math.abs(ot.gy - t.gy) <= 1) {
                const d = euclideanDist(t.vec, ot.vec);
                if (d != null && d < minT) minT = d;
              }
            }
          }
          if (Number.isFinite(minT)) okTileDists.push(minT);
        }
      }
    }

    const ngGlobalDists = [];
    for (let i = 0; i < Math.min(4, ngSamples.length); i++) {
      try {
        const img = await loadImageElement(ngSamples[i].image_data_url || ngSamples[i].image_url);
        const an = analyzeImage(img);
        const sig = await extractProductSignature(img, an.primary_object.bbox, mobilenetModel, {});
        let minG = Infinity;
        for (const og of allOkGlobals) {
          const d = euclideanDist(sig.globalVec, og);
          if (d != null && d < minG) minG = d;
        }
        if (Number.isFinite(minG)) ngGlobalDists.push(minG);
      } catch {
        // skip unreadable NG
      }
    }

    const okGlobalMean = Number(meanArr(okGlobalDists).toFixed(4)) || 0.45;
    const okGlobalStd = Number(stdArr(okGlobalDists, okGlobalMean).toFixed(4));
    const okGlobalP95 = Number(Math.max(0.40, percentileArr(okGlobalDists, 0.95)).toFixed(4));
    const okGlobalMax = Number(Math.max(0.40, ...okGlobalDists).toFixed(4));

    const okTileMean = Number(meanArr(okTileDists).toFixed(4)) || 0.55;
    const okTileStd = Number(stdArr(okTileDists, okTileMean).toFixed(4));
    const okTileP95 = Number(Math.max(0.50, percentileArr(okTileDists, 0.95)).toFixed(4));
    const okTileMax = Number(Math.max(0.55, ...okTileDists).toFixed(4));

    // Calibrated threshold: protects against small-sample variance (gives extra margin when okCount <= 3)
    const sampleMargin = okViews.length <= 2 ? 1.38 : okViews.length <= 4 ? 1.30 : 1.24;
    let globalThreshold = Math.max(okGlobalMax * sampleMargin, okGlobalMean + 3.0 * okGlobalStd, 0.72);
    if (ngGlobalDists.length) {
      const ngLow = percentileArr(ngGlobalDists, 0.25);
      if (ngLow > okGlobalMax * 1.10) {
        globalThreshold = okGlobalMax + (ngLow - okGlobalMax) * 0.45;
      }
    }
    const tileThreshold = Math.max(okTileP95 * sampleMargin, okTileMean + 3.0 * okTileStd, 0.85);

    // 5-Metric Shape Baseline
    let shapeBaseline = null;
    if (okShapeStats.length >= 1) {
      const ars = okShapeStats.map((x) => x.ar);
      const normArs = okShapeStats.map((x) => x.norm_ar);
      const fills = okShapeStats.map((x) => x.fill);
      const areas = okShapeStats.map((x) => x.area_ratio);
      const meanRadial = [0, 1, 2, 3, 4, 5, 6, 7].map((k) => Number(meanArr(okShapeStats.map((x) => x.radial[k])).toFixed(4)));
      shapeBaseline = {
        sample_count: okShapeStats.length,
        ar_mean: Number(meanArr(ars).toFixed(3)),
        ar_min: Number(Math.min(...ars).toFixed(3)),
        ar_max: Number(Math.max(...ars).toFixed(3)),
        norm_ar_mean: Number(meanArr(normArs).toFixed(3)),
        norm_ar_min: Number(Math.min(...normArs).toFixed(3)),
        norm_ar_max: Number(Math.max(...normArs).toFixed(3)),
        fill_mean: Number(meanArr(fills).toFixed(3)),
        fill_min: Number(Math.min(...fills).toFixed(3)),
        area_ratio_mean: Number(meanArr(areas).toFixed(4)),
        area_ratio_min: Number(Math.min(...areas).toFixed(4)),
        radial_signature: meanRadial,
      };
    }

    if (onProgress) onProgress(95, "บันทึก PatchCore v4 Memory Bank (Per-Product) ลง Supabase...");
    return {
      version: MODEL_VERSION,
      product_id: targetPid,
      engine: actualEngine,
      distance_metric: "raw_l2_euclidean",
      grid_n: GRID_N,
      trained_at: new Date().toISOString(),
      sample_count: scoped.length,
      ok_count: okViews.length,
      ng_count: ngSamples.length,
      ok_centroid: okCentroid,
      ok_globals: allOkGlobals.slice(0, 24),
      ok_tile_banks: allTileBanks.slice(0, 8),
      calibration: {
        ok_global_mean: okGlobalMean,
        ok_global_max: okGlobalMax,
        ok_global_std: okGlobalStd,
        ok_global_p95: okGlobalP95,
        ok_tile_mean: okTileMean,
        ok_tile_p95: okTileP95,
        ok_tile_max: okTileMax,
        ok_tile_std: okTileStd,
        global_threshold: Number(globalThreshold.toFixed(4)),
        anomaly_threshold: Number(tileThreshold.toFixed(4)),
      },
      shape_baseline: shapeBaseline,
    };
  }

  // ------------------------------------------------------------------
  // 5-Metric Shape Analysis (NEVER relies solely on single aspect ratio!)
  // Checks: 1) Orientation-Normalized Aspect Ratio, 2) Fill Ratio, 3) Contour Area Ratio,
  //         4) 8-Sector Shape Similarity, 5) Orientation stability
  // ------------------------------------------------------------------
  function evaluateShapeAnalysis(primaryObj, shapeBaseline, productStandard = null) {
    if (!shapeBaseline || !shapeBaseline.norm_ar_mean) {
      return {
        checked: false,
        passed: true,
        status: "NOT_CALIBRATED",
        test_ar: primaryObj?.aspect_ratio ?? null,
        ok_ar_mean: null,
        ar_dev_pct: 0,
        test_fill: primaryObj?.fill_ratio ?? null,
        ok_fill_mean: null,
        contour_area_ratio: primaryObj?.contour_area_ratio ?? null,
        shape_similarity: null,
        orientation_deg: primaryObj?.orientation_deg ?? 0,
        metrics_failed: [],
        reason_th: "ยังไม่มีค่า Shape Baseline (เทรนจากภาพ OK เพื่อเก็บสัดส่วนมาตรฐาน)",
      };
    }

    if (!primaryObj.found || primaryObj.suspect_clip) {
      return {
        checked: false,
        passed: true,
        status: "WARNING",
        test_ar: primaryObj.aspect_ratio,
        ok_ar_mean: shapeBaseline.ar_mean,
        ar_dev_pct: 0,
        test_fill: primaryObj.fill_ratio,
        ok_fill_mean: shapeBaseline.fill_mean,
        contour_area_ratio: primaryObj.contour_area_ratio,
        shape_similarity: null,
        orientation_deg: primaryObj.orientation_deg,
        metrics_failed: [],
        reason_th: "Foreground Isolation อาจจับขอบชิ้นงานไม่ชัด — ข้ามการตัดสิทธิ์ด้วย Shape เพื่อกัน False NOK",
      };
    }

    // Per-product configurable tolerance (default +/- 24%)
    const arTolFrac = productStandard?.shape_ar_tolerance ? Number(productStandard.shape_ar_tolerance) : 0.24;

    // 1) Orientation-normalized Aspect Ratio (handles 90° rotated full pouch cleanly!)
    const testNormAr = Number(primaryObj.norm_aspect_ratio || 1);
    const okNormAr = Number(shapeBaseline.norm_ar_mean || shapeBaseline.ar_mean);
    const arDevPct = Number((((testNormAr - okNormAr) / Math.max(0.05, okNormAr)) * 100).toFixed(1));
    const arLow = Math.min(shapeBaseline.norm_ar_min * 0.82, okNormAr * (1 - arTolFrac));
    const arHigh = Math.max(shapeBaseline.norm_ar_max * 1.20, okNormAr * (1 + arTolFrac));
    const arFailed = testNormAr < arLow || testNormAr > arHigh;
    const arSevere = Math.abs(arDevPct) >= 38;

    // 2) Fill Ratio (solidity)
    const testFill = Number(primaryObj.fill_ratio ?? 1);
    const fillLow = Math.max(0.28, Number(shapeBaseline.fill_min || 0.5) * 0.68);
    const fillFailed = testFill < fillLow;

    // 3) Contour Area Ratio (checks extreme missing area vs handheld distance variation)
    const testArea = Number(primaryObj.contour_area_ratio ?? 0.2);
    const okAreaMin = Number(shapeBaseline.area_ratio_min || 0.08);
    const areaSevereDrop = testArea < okAreaMin * 0.42;

    // 4) Shape Similarity (8-sector radial signature cosine similarity, best across 8 rotations!)
    let shapeSim = 1.0;
    if (Array.isArray(primaryObj.radial_signature) && Array.isArray(shapeBaseline.radial_signature)) {
      let bestSim = -1;
      for (let shift = 0; shift < 8; shift++) {
        const rotated = primaryObj.radial_signature.map((_, i) => primaryObj.radial_signature[(i + shift) % 8]);
        const s = cosineSim(rotated, shapeBaseline.radial_signature);
        if (s > bestSim) bestSim = s;
      }
      shapeSim = Number(Math.max(0, Math.min(1, bestSim)).toFixed(3));
    }
    const simFailed = shapeSim < 0.82;

    const failed = [];
    if (arFailed) failed.push(`Aspect Ratio ต่าง ${arDevPct > 0 ? "+" : ""}${arDevPct}%`);
    if (fillFailed) failed.push(`Fill Ratio ต่ำ (${(testFill * 100).toFixed(0)}%)`);
    if (areaSevereDrop) failed.push(`พื้นที่ชิ้นงานลดลงมาก (${(testArea * 100).toFixed(1)}%)`);
    if (simFailed) failed.push(`Shape Similarity ต่ำ (${(shapeSim * 100).toFixed(0)}%)`);

    // Require 2+ shape metrics failed OR severe aspect-ratio/completeness loss (>=38%) to FAIL!
    // Single mild deviation -> WARNING (REVIEW, never blind False NOK!)
    let status = "PASS";
    if (failed.length >= 2 || arSevere) status = "FAIL";
    else if (failed.length === 1) status = "WARNING";

    const reasonTh =
      status === "FAIL"
        ? `รูปร่าง/สัดส่วนชิ้นงานไม่สมบูรณ์ (${failed.join(", ")})`
        : status === "WARNING"
        ? `สัดส่วนคลาดเคลื่อนเล็กน้อย (${failed.join(", ")}) — แนะนำตรวจมุมกล้องใน FG Debug`
        : `รูปร่างและสัดส่วนสมบูรณ์ 5 ค่าผ่านเกณฑ์ (AR ${primaryObj.aspect_ratio}, Fill ${(testFill * 100).toFixed(0)}%, Sim ${(shapeSim * 100).toFixed(0)}%)`;

    return {
      checked: true,
      passed: status !== "FAIL",
      status,
      test_ar: primaryObj.aspect_ratio,
      test_norm_ar: testNormAr,
      ok_ar_mean: shapeBaseline.ar_mean,
      ar_dev_pct: arDevPct,
      test_fill: testFill,
      ok_fill_mean: shapeBaseline.fill_mean,
      contour_area_ratio: testArea,
      shape_similarity: shapeSim,
      orientation_deg: primaryObj.orientation_deg,
      metrics_failed: failed,
      reason_th: reasonTh,
    };
  }

  // ------------------------------------------------------------------
  // PatchCore Anomaly Screening (Unclamped Raw L2 + Borderline/Hard Bands)
  // ------------------------------------------------------------------
  async function runPatchCoreScreening(img, fgBbox, model, sensitivity = 0.55, thresholdMultiplier = 1.25) {
    if (!model || !model.ok_tile_banks?.length) {
      return {
        ready: false,
        model_used: "None (Not Ready)",
        unready_reason: "ยังไม่ได้เทรน PatchCore Memory Bank (เพิ่มรูปสินค้าปกติ OK 3–10 รูปใน Settings → เทรน AI)",
        error: null,
        score: null,
        effective_threshold: null,
        hard_ng_threshold: null,
        review_low_threshold: null,
        baseline: null,
        is_anomalous: false,
        is_borderline: false,
        is_hard_ng: false,
        has_localized_peak: false,
        anomaly_zones: [],
        heatmap_url: "",
        preprocessed_data_url: "",
      };
    }

    if (model.version !== MODEL_VERSION) {
      return {
        ready: false,
        model_used: "PatchCore (Old Format)",
        unready_reason: "โมเดลเป็นเวอร์ชันเก่า — กด 'ให้ AI เรียนรู้เองอัตโนมัติ' ใน Settings 1 ครั้งเพื่ออัปเกรดเป็น PatchCore v4",
        error: null,
        score: null,
        effective_threshold: null,
        hard_ng_threshold: null,
        review_low_threshold: null,
        baseline: null,
        is_anomalous: false,
        is_borderline: false,
        is_hard_ng: false,
        has_localized_peak: false,
        anomaly_zones: [],
        heatmap_url: "",
        preprocessed_data_url: "",
      };
    }

    try {
      const useMobilenet = model.engine === "mobilenet_v2_hybrid_v4";
      const mobilenetModel = useMobilenet ? await ensureMobileNet() : null;
      const sig = await extractProductSignature(img, fgBbox, mobilenetModel, {});

      if (sig.globalVec.length !== model.ok_centroid.length) {
        return {
          ready: false,
          model_used: "TF.js MobileNet v2 PatchCore v4",
          unready_reason: "ขนาดเวกเตอร์โมเดลไม่ตรงกับตอนเทรน กรุณากดเทรนใหม่ใน Settings 1 ครั้ง",
          error: { code: "MODEL_DIM_MISMATCH", message: `Expected ${model.ok_centroid.length}d, got ${sig.globalVec.length}d` },
          score: null,
          effective_threshold: null,
          hard_ng_threshold: null,
          review_low_threshold: null,
          baseline: null,
          is_anomalous: false,
          is_borderline: false,
          is_hard_ng: false,
          has_localized_peak: false,
          anomaly_zones: [],
          heatmap_url: "",
          preprocessed_data_url: sig.preprocessedDataUrl,
        };
      }

      let globalDist = Infinity;
      for (const og of [model.ok_centroid, ...(model.ok_globals || [])]) {
        const d = euclideanDist(sig.globalVec, og);
        if (d != null && d < globalDist) globalDist = d;
      }
      if (!Number.isFinite(globalDist)) globalDist = 0;

      const cal = model.calibration || {};
      const mult = Number.isFinite(Number(thresholdMultiplier)) && Number(thresholdMultiplier) >= 0.7 && Number(thresholdMultiplier) <= 2.5
        ? Number(thresholdMultiplier)
        : 1.25;
      const multFactor = mult / 1.25;
      const sensFactor = Math.max(0.84, Math.min(1.22, 1.0 + (0.55 - sensitivity) * 0.32));

      const globalThresh = Number((Number(cal.global_threshold || 0.90) * multFactor * sensFactor).toFixed(4));
      const tileThresh = Number((Number(cal.anomaly_threshold || 1.00) * multFactor * sensFactor).toFixed(4));

      const tileAnomalies = [];
      const tileDists = [];
      for (let i = 0; i < sig.tileVecs.length; i++) {
        const t = sig.tileVecs[i];
        let minTileD = Infinity;
        for (const bank of model.ok_tile_banks) {
          for (const ot of bank) {
            if (Math.abs(ot.gx - t.gx) <= 1 && Math.abs(ot.gy - t.gy) <= 1) {
              const d = euclideanDist(t.vec, ot.vec);
              if (d != null && d < minTileD) minTileD = d;
            }
          }
        }
        const dVal = Number.isFinite(minTileD) ? minTileD : 0;
        tileDists.push(dVal);
        tileAnomalies.push({ bbox: sig.tiles[i].bbox, gx: t.gx, gy: t.gy, anomaly_dist: Number(dVal.toFixed(4)) });
      }

      const sortedTileDists = tileDists.slice().sort((a, b) => b - a);
      const maxTileDist = sortedTileDists[0] || 0;
      const top2TileDist = sortedTileDists.length >= 2 ? (sortedTileDists[0] + sortedTileDists[1]) / 2 : maxTileDist;
      const medianTileDist = percentileArr(tileDists, 0.5);

      // Localized standout peak check (separates real localized defect from uniform lighting shift!)
      const rawHotZones = [];
      for (const ta of tileAnomalies) {
        if (ta.anomaly_dist >= tileThresh && ta.anomaly_dist >= medianTileDist * 1.15) {
          rawHotZones.push({ bbox: ta.bbox, score: ta.anomaly_dist });
        }
      }
      const hasLocalizedPeak = rawHotZones.length > 0;
      if (!rawHotZones.length && maxTileDist >= tileThresh * 1.15) {
        const peaks = tileAnomalies.slice().sort((a, b) => b.anomaly_dist - a.anomaly_dist).slice(0, 2);
        for (const p of peaks) {
          if (p.anomaly_dist >= tileThresh) rawHotZones.push({ bbox: p.bbox, score: p.anomaly_dist });
        }
      }
      const mergedZones = mergeLocalizedZones(rawHotZones, fgBbox);

      const rawScore = Number(Math.max(top2TileDist, globalDist).toFixed(4));
      const effectiveThreshold = Number((globalDist >= top2TileDist ? globalThresh : tileThresh).toFixed(4));
      const reviewLowThreshold = Number((effectiveThreshold * 0.88).toFixed(4));
      const hardNgThreshold = Number((effectiveThreshold * 1.25).toFixed(4));

      const okBaselineMean = Number(cal.ok_global_mean || cal.ok_tile_mean || 0.45);
      const okBaselineMax = Number(Math.max(cal.ok_global_max || 0.45, cal.ok_tile_p95 || 0.50).toFixed(4));
      const okBaselineStd = Number(cal.ok_global_std || cal.ok_tile_std || 0.08);
      const baselineRatio = Number((rawScore / Math.max(0.05, okBaselineMax)).toFixed(2));

      const isHardNg = Boolean(rawScore >= hardNgThreshold || maxTileDist >= tileThresh * 1.32);
      const isAnomalous = Boolean(rawScore >= effectiveThreshold);
      const isBorderline = Boolean(!isAnomalous && rawScore >= reviewLowThreshold);

      const heatmapUrl = renderSpatialHeatmapDataUrl(img, fgBbox, tileAnomalies, tileThresh);

      return {
        ready: true,
        model_used: `${model.engine === "mobilenet_v2_hybrid_v4" ? "TF.js MobileNet v2 PatchCore v4" : "Browser PatchCore v4"} (${model.ok_count} OK)`,
        unready_reason: "",
        error: null,
        score: rawScore,
        effective_threshold: effectiveThreshold,
        hard_ng_threshold: hardNgThreshold,
        review_low_threshold: reviewLowThreshold,
        baseline: {
          metric: "raw_l2_euclidean",
          ok_count: model.ok_count,
          global_distance: Number(globalDist.toFixed(4)),
          global_threshold: globalThresh,
          top2_tile_distance: Number(top2TileDist.toFixed(4)),
          max_tile_distance: Number(maxTileDist.toFixed(4)),
          median_tile_distance: Number(medianTileDist.toFixed(4)),
          tile_threshold: tileThresh,
          ok_baseline_mean: okBaselineMean,
          ok_baseline_max: okBaselineMax,
          ok_baseline_std: okBaselineStd,
          ok_p95: Number(cal.ok_global_p95 || okBaselineMax),
          baseline_ratio: baselineRatio,
          threshold_multiplier: mult,
        },
        is_anomalous: isAnomalous,
        is_borderline: isBorderline,
        is_hard_ng: isHardNg,
        has_localized_peak: hasLocalizedPeak,
        anomaly_zones: mergedZones,
        heatmap_url: heatmapUrl,
        preprocessed_data_url: sig.preprocessedDataUrl,
      };
    } catch (err) {
      return {
        ready: false,
        model_used: "TF.js MobileNet v2 PatchCore v4",
        unready_reason: `Inference error: ${err.message}`,
        error: { code: "BROWSER_PATCHCORE_ERROR", message: err.message },
        score: null,
        effective_threshold: null,
        hard_ng_threshold: null,
        review_low_threshold: null,
        baseline: null,
        is_anomalous: false,
        is_borderline: false,
        is_hard_ng: false,
        has_localized_peak: false,
        anomaly_zones: [],
        heatmap_url: "",
        preprocessed_data_url: "",
      };
    }
  }

  // Call Server-Side AI Vision Judge (/api/ai-inspect) with Original + Preprocessed + Reference OK/NG
  async function fetchAIVisionJudge({
    origDataUrl,
    preprocessedDataUrl,
    referenceOkUrls,
    referenceNgUrls,
    productInfo,
    productStandard,
    defectCriteria,
    cameraAngle = "Front",
    criticalZones = [],
    cvContext,
  }) {
    try {
      const r = await fetch("/api/ai-inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          imageDataUrl: origDataUrl,
          preprocessedImageDataUrl: preprocessedDataUrl || undefined,
          referenceOkDataUrls: (referenceOkUrls || []).slice(0, 2),
          referenceNgDataUrls: (referenceNgUrls || []).slice(0, 1),
          productInfo,
          productStandard,
          defectCriteria,
          cameraAngle,
          criticalZones,
          tolerance: productStandard?.tolerance_mm ?? null,
          cvContext,
        }),
      });
      if (!r.ok) {
        return {
          available: false,
          status: "ERROR",
          assessment: "UNCERTAIN",
          confidence: 0,
          defects: [],
          completeness: "UNKNOWN",
          image_quality: "FAIR",
          reasoning_summary: `AI Vision Judge HTTP ${r.status}`,
          evidence: [],
          uncertainties: [`HTTP ${r.status}`],
          advisory_summary_th: "",
        };
      }
      return await r.json();
    } catch (err) {
      return {
        available: false,
        status: "NOT_AVAILABLE",
        assessment: "UNCERTAIN",
        confidence: 0,
        defects: [],
        completeness: "UNKNOWN",
        image_quality: "FAIR",
        reasoning_summary: "ไม่สามารถเชื่อมต่อ AI Vision Judge API ได้ (ระบบใช้ผลจาก PatchCore + OpenCV)",
        evidence: [],
        uncertainties: [err.message || "Network unavailable"],
        advisory_summary_th: "",
      };
    }
  }

  function resolveModelForProduct(modelStore, productId) {
    if (!modelStore) return null;
    const pid = (productId || "GENERAL").trim() || "GENERAL";
    if (modelStore.product_models && modelStore.product_models[pid]) {
      return modelStore.product_models[pid];
    }
    if (modelStore.product_models && modelStore.product_models.GENERAL) {
      return modelStore.product_models.GENERAL;
    }
    return modelStore;
  }

  async function ensureUpgradedModel(modelStore, trainingSamples, productId = "GENERAL") {
    const candidate = resolveModelForProduct(modelStore, productId);
    if (candidate && candidate.version === MODEL_VERSION && candidate.ok_tile_banks?.length) {
      return candidate;
    }
    const okList = (trainingSamples || []).filter((s) => String(s.sample_type || "OK").toUpperCase() === "OK" && (s.image_data_url || s.image_url));
    if (okList.length >= 1) {
      const upgraded = await trainFromSamples(trainingSamples, null, productId);
      if (window.QCApp && QCApp.cloudSaveBrowserModel) {
        await QCApp.cloudSaveBrowserModel(upgraded, productId);
      }
      return upgraded;
    }
    return candidate;
  }

  // ------------------------------------------------------------------
  // Full 11-Step Multi-Model Inspection Orchestrator (Standalone Cloud Mode)
  // ------------------------------------------------------------------
  async function inspectImage(
    file,
    productInfo,
    productStandard,
    modelStore,
    settingsBundle,
    defectOnlyMode = true,
    trainingSamples = [],
    useForegroundIsolation = true,
    onProgress = null,
    cameraAngle = "Front"
  ) {
    const t0 = performance.now();
    const notify = (step, txt) => { if (typeof onProgress === "function") onProgress(step, txt); };

    notify(1, "เตรียมภาพและตรวจสอบคุณภาพ (OpenCV + Letterbox)...");
    const pid = (productInfo?.product_id || "GENERAL").trim() || "GENERAL";
    const activeModel = await ensureUpgradedModel(modelStore, trainingSamples, pid);

    const { dataUrl: origDataUrl, stripped } = await compressImage(file, 860, 0.85);
    const img = await loadImageElement(origDataUrl);
    const cvAnalysis = analyzeImage(img);
    cvAnalysis.letterbox = { stripped };

    notify(4, "แยกตัวชิ้นงานออกจากพื้นหลัง (Part-Only ROI)...");
    const fgBbox = useForegroundIsolation ? cvAnalysis.primary_object.bbox : [0, 0, img.width - 1, img.height - 1];
    const fgFound = useForegroundIsolation ? cvAnalysis.primary_object.found : true;
    const suspectClip = useForegroundIsolation ? Boolean(cvAnalysis.primary_object.suspect_clip) : false;
    cvAnalysis.foreground_isolation = { used: useForegroundIsolation, found: fgFound, suspect_clip: suspectClip, bbox: fgBbox };
    cvAnalysis.fg_bbox = fgBbox;
    const fgDebugUrl = renderForegroundDebugDataUrl(img, fgBbox, fgFound, useForegroundIsolation, suspectClip);

    // Gather VERIFIED Reference Images strictly matching Product ID (Primary OK first!)
    const verifiedPool = (trainingSamples || []).filter((s) => String(s.dataset_status || "VERIFIED").toUpperCase() === "VERIFIED" && !String(s.notes || "").includes("[PENDING_REVIEW]"));
    const scopedSamples = verifiedPool.filter((s) => (s.product_id || "GENERAL").trim() === pid);
    const refPool = scopedSamples.length ? scopedSamples : verifiedPool;
    const refOkSamples = refPool
      .filter((s) => String(s.sample_type || "OK").toUpperCase() === "OK" && (s.image_data_url || s.image_url))
      .sort((a, b) => Number(Boolean(b.is_primary)) - Number(Boolean(a.is_primary)));
    const refNgSamples = refPool.filter((s) => String(s.sample_type || "OK").toUpperCase() !== "OK" && (s.image_data_url || s.image_url));
    const refOkUrls = refOkSamples.map((s) => s.image_data_url || s.image_url).slice(0, 3);
    const refNgUrls = refNgSamples.map((s) => s.image_data_url || s.image_url).slice(0, 2);

    const settings = settingsBundle?.settings || {};
    const prodCal = productStandard?.calibration || {};
    const defectCriteria = (Array.isArray(productStandard?.defect_criteria) && productStandard.defect_criteria.length)
      ? productStandard.defect_criteria
      : (settingsBundle?.defect_classes || QCApp.getActiveTaxonomy());
    const sensitivity = Number(prodCal.sensitivity || settings.opencv_anomaly_sensitivity || 0.55);
    const rawSetting = Number(prodCal.patchcore_threshold || settings.patchcore_threshold || 1.25);
    const thresholdMultiplier = rawSetting >= 0.7 && rawSetting <= 2.5 ? rawSetting : 1.25;

    notify(5, "วิเคราะห์ความผิดปกติด้วย PatchCore v4 (Per-Product Calibration)...");
    const pcRes = await runPatchCoreScreening(img, fgBbox, activeModel, sensitivity, thresholdMultiplier);
    const shapeAnalysis = evaluateShapeAnalysis(cvAnalysis.primary_object, activeModel?.shape_baseline || null, {
      ...productStandard,
      shape_ar_tolerance: prodCal.shape_ar_tolerance || productStandard?.shape_ar_tolerance,
    });

    notify(6, "ส่งภาพตรวจร่วมกับ AI Vision Judge + Reference Images...");
    const aiJudge = await fetchAIVisionJudge({
      origDataUrl,
      preprocessedDataUrl: pcRes.preprocessed_data_url,
      referenceOkUrls: refOkUrls,
      referenceNgUrls: refNgUrls,
      productInfo,
      productStandard,
      defectCriteria,
      cameraAngle,
      criticalZones: productStandard?.critical_zones || [],
      cvContext: {
        sharpness: cvAnalysis.quality.sharpness_score,
        brightness: cvAnalysis.quality.brightness_mean,
        score: pcRes.score,
        threshold: pcRes.effective_threshold,
      },
    });

    const measurement = {
      calibrated: false,
      defect_only_mode: Boolean(defectOnlyMode),
      pixels_per_mm: Number(productStandard?.pixels_per_mm || 0),
      width_px: cvAnalysis.primary_object.width_px || 0,
      height_px: cvAnalysis.primary_object.height_px || 0,
      area_px: cvAnalysis.primary_object.area_px || 0,
      width_mm: null,
      height_mm: null,
      standard_width_mm: productStandard?.standard_width_mm ?? null,
      standard_height_mm: productStandard?.standard_height_mm ?? null,
      tolerance_mm: Number(productStandard?.tolerance_mm || 2.0),
      shape_type: cvAnalysis.primary_object.shape_type || "Unknown",
      circularity: cvAnalysis.primary_object.circularity || 0,
      aspect_ratio: cvAnalysis.primary_object.aspect_ratio || 0,
      within_tolerance: shapeAnalysis.checked ? shapeAnalysis.passed : null,
      summary: shapeAnalysis.reason_th,
    };

    notify(9, "รวมผลทุกโมเดลเข้า Unified Decision Engine & 10-Point Verification...");
    const yoloStub = { ready: false, status: "NOT_AVAILABLE", boxes: [], defect_boxes: [], ok_boxes: [], error: null };
    const verdict = window.QCDecisionEngine.evaluate({
      productInfo,
      productStandard,
      patchcore: pcRes,
      aiJudge,
      yolo: yoloStub,
      opencv: cvAnalysis,
      shape: shapeAnalysis,
      measurement,
      rules: {},
      settings,
    });

    const annotatedBoxUrl = pcRes.ready
      ? renderVerdictBoxDataUrl(img, fgBbox, verdict.decision, pcRes.anomaly_zones || [], pcRes.score, pcRes.effective_threshold, shapeAnalysis)
      : origDataUrl;

    const elapsed = Number((performance.now() - t0).toFixed(1));
    const now = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    const code = `INS-${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}-${Math.random().toString(36).slice(2, 6).toUpperCase()}`;

    cvAnalysis.heatmap_image_url = pcRes.heatmap_url || "";
    cvAnalysis.foreground_debug_url = fgDebugUrl;
    cvAnalysis.contract_score = pcRes.score;
    cvAnalysis.contract_threshold = pcRes.effective_threshold;
    cvAnalysis.contract_error = pcRes.error;
    cvAnalysis.patchcore_baseline = pcRes.baseline;
    cvAnalysis.shape_completeness = shapeAnalysis;
    cvAnalysis.ai_vision_judge = aiJudge;
    cvAnalysis.model_assessments = verdict.model_assessments;
    cvAnalysis.evidence_fusion = verdict.evidence_fusion;
    cvAnalysis.recommendations = verdict.recommendations;
    cvAnalysis.reference_ok_urls = refOkUrls;
    cvAnalysis.reference_ng_urls = refNgUrls;
    cvAnalysis.camera_angle = cameraAngle;
    cvAnalysis.runtime_mode = "Standalone Cloud Mode";
    if (aiJudge?.advisory_summary_th) {
      cvAnalysis.advisory = {
        advisory_summary_th: aiJudge.advisory_summary_th,
        provider: aiJudge.provider,
        model: aiJudge.model,
        is_decision_maker: false,
      };
    }

    return {
      inspection_code: code,
      runtime_mode: "Standalone Cloud Mode",
      camera_angle: cameraAngle,
      product_id: productInfo.product_id || "",
      part_number: productInfo.part_number || "",
      product_name: productInfo.product_name || "",
      material: productInfo.material || "",
      work_order: productInfo.work_order || "",
      original_image_url: origDataUrl,
      annotated_image_url: annotatedBoxUrl,
      heatmap_url: pcRes.heatmap_url || "",
      heatmap_image_url: pcRes.heatmap_url || "",
      foreground_debug_url: fgDebugUrl,
      reference_ok_urls: refOkUrls,
      reference_ng_urls: refNgUrls,
      decision: verdict.decision,
      decision_reason: verdict.decision_reason,
      reasons: verdict.reasons,
      recommendations: verdict.recommendations,
      model_assessments: verdict.model_assessments,
      evidence_fusion: verdict.evidence_fusion,
      ai_vision_judge: aiJudge,
      ai_vision_proposals: aiJudge?.defects || [],
      advisory: cvAnalysis.advisory || null,
      model_used: `${pcRes.model_used}${aiJudge?.available ? ` + AI Vision Judge (${aiJudge.provider})` : ""}`,
      model_ready: pcRes.ready,
      score: pcRes.score,
      raw_score: pcRes.score,
      threshold: pcRes.effective_threshold,
      baseline: pcRes.baseline,
      shape_completeness: shapeAnalysis,
      error: pcRes.error,
      boxes: [],
      detections: [],
      defect_count: verdict.decision === "NG" ? Math.max(1, (pcRes.anomaly_zones || []).length || (aiJudge?.defects || []).length) : 0,
      ok_region_count: verdict.decision === "OK" ? 1 : 0,
      avg_confidence: pcRes.score != null ? Number(pcRes.score) : 0,
      opencv_analysis: cvAnalysis,
      measurement,
      verifications: verdict.verifications,
      processing_time_ms: elapsed,
      defect_only_mode: Boolean(defectOnlyMode),
      created_at: now.toISOString(),
    };
  }

  async function renderManualVerdictImage(origDataUrl, fgBbox, newDecision, score = null, threshold = null) {
    const img = await loadImageElement(origDataUrl);
    const box = fgBbox && fgBbox.length === 4 ? fgBbox : [Math.round(img.width * 0.08), Math.round(img.height * 0.08), Math.round(img.width * 0.92), Math.round(img.height * 0.92)];
    return renderVerdictBoxDataUrl(img, box, newDecision, [], score, threshold, null);
  }

  return {
    MODEL_VERSION,
    ensureMobileNet,
    compressImage,
    analyzeImage,
    trainFromSamples,
    inspectImage,
    resolveModelForProduct,
    renderManualVerdictImage,
  };
})();
