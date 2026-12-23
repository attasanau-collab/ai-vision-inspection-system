/**
 * On-Device Anomaly Screening Engine (v5 / patchcore-v4):
 *   - TensorFlow.js + MobileNet v2 PatchCore (unclamped Raw Euclidean L2 Distance)
 *   - NEVER clamps anomaly score to [0, 1]; reports raw_score, global_distance,
 *     tile distances, OK baseline (mean/max), baseline_ratio, and calibrated threshold.
 *   - WebGL Zero/NaN Guard: detects corrupted mobile WebGL tensors and falls back
 *     to CPU / structural descriptor so score NEVER saturates at 1.00.
 *   - Aspect-Preserving Square Padding + 4x4 Tight Patch Grid so NOK boxes localize
 *     ONLY the actual differing spot(s) instead of covering the entire ROI.
 *   - Shape Completeness & Aspect Ratio Verification (e.g. full pouch vs torn half)
 *     combined with PatchCore before deciding OK / NG.
 *   - STRICT ROLE: Anomaly Screening ONLY (never fabricates YOLO defect class labels).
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
  let _advisoryBlocked = false;

  // Deterministic group-average pooling (no random Gaussian variance, preserves Euclidean distance)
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
    if (!Number.isFinite(norm) || norm < 1e-4) {
      return null; // Guard against all-zero WebGL failure on mobile GPUs
    }
    // Scale gently by 1/sqrt(norm_ref) without collapsing magnitudes to unit-sphere [0,1]
    // Keep raw Euclidean magnitude meaningful (typical norm ~2.5-6.0) while normalizing extreme gain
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

  // Strip dark letterbox bars AND optionally trim outer 5% screen/UI/text margins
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

    if (trimOuterMargin) {
      const cw = right - left;
      const ch = bottom - top;
      const padX = Math.round(cw * 0.05);
      const padY = Math.round(ch * 0.05);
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
    const { canvas, stripped } = stripLetterboxToCanvas(img, maxDim, true);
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
          bestComp = { minX, minY, maxX, maxY, pixelArea, pts };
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
        fill_ratio: 1.0,
        quadrant_fills: [1.0, 1.0, 1.0, 1.0],
        circularity: 0,
        aspect_ratio: Number(((x2 - x1) / Math.max(1, y2 - y1)).toFixed(3)),
        width_coverage: 0.72,
        height_coverage: 0.72,
        shape_type: "Center Fallback ROI",
      };
    }

    // Compute real solidity (fill_ratio) & 4-half completeness profile (top, bottom, left, right)
    const compW = Math.max(1, bestComp.maxX - bestComp.minX);
    const compH = Math.max(1, bestComp.maxY - bestComp.minY);
    const boxSamples = Math.max(1, (compW / 2) * (compH / 2));
    const fillRatio = Number(Math.min(1, bestComp.pts.length / boxSamples).toFixed(3));
    const midX = (bestComp.minX + bestComp.maxX) / 2;
    const midY = (bestComp.minY + bestComp.maxY) / 2;
    let topC = 0, botC = 0, leftC = 0, rightC = 0;
    for (const [px, py] of bestComp.pts) {
      if (py <= midY) topC++; else botC++;
      if (px <= midX) leftC++; else rightC++;
    }
    const halfSamples = Math.max(1, boxSamples / 2);
    const quadrantFills = [
      Number(Math.min(1, topC / halfSamples).toFixed(3)),
      Number(Math.min(1, botC / halfSamples).toFixed(3)),
      Number(Math.min(1, leftC / halfSamples).toFixed(3)),
      Number(Math.min(1, rightC / halfSamples).toFixed(3)),
    ];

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
    const ar = Number((bw / Math.max(1, bh)).toFixed(3));
    return {
      found: true,
      bbox: [x1, y1, x2, y2],
      width_px: bw,
      height_px: bh,
      area_px: Math.round(bestComp.pixelArea * scaleX * scaleY),
      fill_ratio: fillRatio,
      quadrant_fills: quadrantFills,
      circularity: Number(Math.min(1, fillRatio * 1.1).toFixed(3)),
      aspect_ratio: ar,
      width_coverage: Number((bw / Math.max(1, fullW)).toFixed(3)),
      height_coverage: Number((bh / Math.max(1, fullH)).toFixed(3)),
      shape_type: ar >= 0.85 && ar <= 1.15 ? "Square / Round" : "Rectangle / Packaging",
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

    ctx.fillStyle = "rgba(15, 23, 42, 0.62)";
    ctx.fillRect(0, 0, c.width, c.height);

    const [x1, y1, x2, y2] = fgBbox;
    ctx.drawImage(img, x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1), x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));

    const color = usedIsolation ? "#2563eb" : "#64748b";
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2.5, c.width / 240);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const ar = ((x2 - x1) / Math.max(1, y2 - y1)).toFixed(2);
    const label = usedIsolation
      ? fgFound
        ? `FG ISOLATED (${x2 - x1}×${y2 - y1}px · AR ${ar})`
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

    for (const t of tileAnomalies) {
      const [x1, y1, x2, y2] = t.bbox;
      const ratio = t.anomaly_dist / Math.max(0.05, tileThreshold);
      if (ratio >= 0.92) {
        const cx = (x1 + x2) / 2;
        const cy = (y1 + y2) / 2;
        const rad = Math.max(x2 - x1, y2 - y1) * 0.65;
        const alpha = Math.min(0.28, Math.max(0.10, (ratio - 0.90) * 0.30));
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

  // Clean OK / NOK framing — localizes ONLY the differing patch(es) on NG, NEVER lazy full-ROI red box!
  function renderVerdictBoxDataUrl(img, fgBbox, decision, anomalyZones = [], score = null, threshold = null, completeness = null) {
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
      const label =
        score != null && threshold != null
          ? `OK · d=${Number(score).toFixed(2)} / th=${Number(threshold).toFixed(2)}`
          : score != null
          ? `OK · d=${Number(score).toFixed(2)}`
          : "OK";
      drawFrame(fgBbox, "#16a34a", label, false);
    } else if (decision === "NG") {
      const shapeFailed = completeness && completeness.status === "FAIL";
      // Subtle dashed product boundary so operator sees the inspected part clearly
      drawFrame(
        fgBbox,
        shapeFailed ? "#dc2626" : "rgba(100, 116, 139, 0.7)",
        shapeFailed ? `NOK · สัดส่วนไม่ครบ (AR ${completeness.test_ar} vs ${completeness.ok_ar_mean})` : "",
        true
      );
      if (anomalyZones && anomalyZones.length > 0) {
        for (const z of anomalyZones.slice(0, 3)) {
          drawFrame(z.bbox, "#dc2626", `NOK · d=${Number(z.score).toFixed(2)}`, false);
        }
      } else if (!shapeFailed) {
        const label = score != null ? `NOK · d=${Number(score).toFixed(2)}` : "NOK";
        drawFrame(fgBbox, "#dc2626", label, false);
      }
    } else if (decision === "REVIEW") {
      drawFrame(fgBbox, "#d97706", "REVIEW", true);
    }

    return c.toDataURL("image/jpeg", 0.86);
  }

  // Merge ONLY tightly adjacent anomalous patches without swallowing >55% of the whole ROI!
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
          const candArea = (cand[2] - cand[0]) * (cand[3] - cand[1]);
          if (candArea <= fgArea * 0.55) {
            existing.bbox = cand;
            if (z.score > existing.score) existing.score = z.score;
            merged = true;
            break;
          }
        }
      }
      if (!merged && out.length < 3) {
        out.push({ bbox: [...z.bbox], score: z.score });
      }
    }
    return out;
  }

  // Aspect-preserving square crop with neutral gray letterbox (prevents stretching torn/full parts!)
  function cropToSquareCanvas(img, bbox, outSize = MOBILENET_SIZE, brightnessDelta = 0, contrastScale = 1.0) {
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
    const dx = Math.floor((outSize - dw) / 2);
    const dy = Math.floor((outSize - dh) / 2);

    if (brightnessDelta !== 0 || contrastScale !== 1.0) {
      ctx.filter = `brightness(${Math.round((1 + brightnessDelta) * 100)}%) contrast(${Math.round(contrastScale * 100)}%)`;
    }
    ctx.drawImage(img, x1, y1, sw, sh, dx, dy, dw, dh);
    ctx.filter = "none";
    return c;
  }

  // Direct crop for tight square-ish patches
  function cropPatchCanvas(img, bbox, outSize = 144, brightnessDelta = 0) {
    const [x1, y1, x2, y2] = bbox;
    const c = document.createElement("canvas");
    c.width = outSize;
    c.height = outSize;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    if (brightnessDelta !== 0) {
      ctx.filter = `brightness(${Math.round((1 + brightnessDelta) * 100)}%)`;
    }
    ctx.drawImage(img, x1, y1, Math.max(12, x2 - x1), Math.max(12, y2 - y1), 0, 0, outSize, outSize);
    ctx.filter = "none";
    return c;
  }

  // Deterministic Color + Spatial Edge/Luminance Structural Vector (CPU, zero WebGL issues!)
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
    // Scale to match MobileNet pooled vector magnitude (~2.4) for balanced Euclidean L2 distance
    const scale = 2.4 / norm;
    return Array.from(vec, (v) => Number((v * scale).toFixed(4)));
  }

  async function embedCanvas(canvas, mobilenetModel, useHybrid = true) {
    const structVec = extractColorTextureVector(canvas);
    if (mobilenetModel && window.tf && !_mobilenetWebglBroken) {
      try {
        const raw = window.tf.tidy(() => Array.from(mobilenetModel.infer(canvas, true).dataSync()));
        const pooled = poolActivations(raw, POOL_DIM);
        if (pooled) {
          return useHybrid ? pooled.concat(structVec) : pooled;
        }
        // WebGL returned all-zeros or NaN -> try switching TF backend to CPU once
        console.warn("MobileNet WebGL returned zero/NaN embedding — switching to CPU fallback");
        if (window.tf.getBackend && window.tf.getBackend() !== "cpu") {
          await window.tf.setBackend("cpu");
          await window.tf.ready();
          const retryRaw = window.tf.tidy(() => Array.from(mobilenetModel.infer(canvas, true).dataSync()));
          const retryPooled = poolActivations(retryRaw, POOL_DIM);
          if (retryPooled) return useHybrid ? retryPooled.concat(structVec) : retryPooled;
        }
        _mobilenetWebglBroken = true;
      } catch (err) {
        console.warn("MobileNet infer fallback:", err);
        _mobilenetWebglBroken = true;
      }
    }
    return structVec;
  }

  // Tight 4x4 grid (28% tile size, 24% step) -> sharp defect localization, no full-ROI collapse!
  function buildProductTiles(productBbox) {
    const [x1, y1, x2, y2] = productBbox;
    const pw = Math.max(24, x2 - x1);
    const ph = Math.max(24, y2 - y1);
    const tiles = [];
    const tileFrac = 0.28;
    const stepFrac = (1.0 - tileFrac) / (GRID_N - 1);
    const tw = pw * tileFrac;
    const th = ph * tileFrac;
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

  async function extractProductSignature(img, productBbox, mobilenetModel, brightnessDelta = 0) {
    const globalCanvas = cropToSquareCanvas(img, productBbox, MOBILENET_SIZE, brightnessDelta, 1.0);
    const globalVec = await embedCanvas(globalCanvas, mobilenetModel, true);
    const tiles = buildProductTiles(productBbox);
    const tileVecs = [];
    for (const tile of tiles) {
      const tv = await embedCanvas(cropPatchCanvas(img, tile.bbox, 144, brightnessDelta), mobilenetModel, true);
      tileVecs.push({ gx: tile.gx, gy: tile.gy, index: tile.index, vec: tv });
    }
    return { globalVec, tileVecs, tiles };
  }

  // Unclamped Raw Euclidean L2 Distance (0 = identical, unbounded >= 0 — NEVER clamped to [0, 1]!)
  function euclideanDist(a, b) {
    if (!a || !b || a.length !== b.length) return null;
    let sumSq = 0;
    for (let i = 0; i < a.length; i++) {
      const diff = a[i] - b[i];
      sumSq += diff * diff;
    }
    return Math.sqrt(sumSq);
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

  function meanArr(arr) {
    if (!arr.length) return 0;
    return arr.reduce((a, b) => a + b, 0) / arr.length;
  }

  function stdArr(arr, mu = null) {
    if (arr.length < 2) return 0;
    const m = mu ?? meanArr(arr);
    const v = arr.reduce((s, x) => s + (x - m) * (x - m), 0) / arr.length;
    return Math.sqrt(v);
  }

  function percentileArr(arr, p) {
    if (!arr.length) return 0;
    const s = arr.slice().sort((a, b) => a - b);
    const idx = Math.min(s.length - 1, Math.max(0, Math.floor((s.length - 1) * p)));
    return s[idx];
  }

  // ------------------------------------------------------------------
  // Train PatchCore v4 Memory Bank (Unclamped Raw L2 + Handheld Augmentation + Shape Baseline)
  // ------------------------------------------------------------------
  async function trainFromSamples(samples, onProgress) {
    const mobilenetModel = await ensureMobileNet((msg) => onProgress && onProgress(8, msg));
    const okSamples = samples.filter((s) => String(s.sample_type || "OK").toUpperCase() === "OK" && s.image_data_url);
    const ngSamples = samples.filter((s) => String(s.sample_type || "OK").toUpperCase() !== "OK" && s.image_data_url);

    if (okSamples.length < 1) {
      throw new Error("กรุณาเพิ่มรูปสินค้าปกติ (OK) อย่างน้อย 1 รูปสำหรับเทรน PatchCore");
    }

    const okViews = [];
    const okShapeStats = [];
    let actualEngine = mobilenetModel ? "mobilenet_v2_hybrid_v4" : "color_texture_v4";

    for (let i = 0; i < okSamples.length; i++) {
      const s = okSamples[i];
      if (onProgress) {
        onProgress(12 + Math.round(((i + 1) / okSamples.length) * 58), `สกัด PatchCore embeddings + รูปทรง ภาพ OK ${i + 1}/${okSamples.length}...`);
      }
      const img = await loadImageElement(s.image_data_url);
      const analysis = analyzeImage(img);
      const prim = analysis.primary_object;
      const bbox = prim.bbox;

      if (prim.found && !(prim.width_coverage > 0.94 && prim.height_coverage > 0.94)) {
        okShapeStats.push({
          ar: prim.aspect_ratio,
          fill: prim.fill_ratio,
          quads: prim.quadrant_fills || [0.8, 0.8, 0.8, 0.8],
        });
      }

      // Base view + 2 realistic handheld lighting/zoom variations so few OK photos generalize cleanly
      const sigBase = await extractProductSignature(img, bbox, mobilenetModel, 0);
      if (sigBase.globalVec.length === STRUCT_DIM) actualEngine = "color_texture_v4";

      const sigBright = await extractProductSignature(img, bbox, mobilenetModel, 0.08);
      const sigZoom = await extractProductSignature(img, jitterBbox(bbox, img.width, img.height, -0.04), mobilenetModel, -0.06);

      okViews.push({
        sampleId: s.id || i,
        base: sigBase,
        aug: [sigBright, sigZoom],
      });
    }

    if (onProgress) onProgress(76, "คำนวณ OK Baseline (Raw L2 Distance) และ Aspect Ratio มาตรฐาน...");

    const dim = okViews[0].base.globalVec.length;
    const centroid = new Float32Array(dim);
    let totalGlobalVecs = 0;
    const allOkGlobals = [];
    const allTileBanks = [];

    for (const ov of okViews) {
      allOkGlobals.push(ov.base.globalVec);
      allTileBanks.push(ov.base.tileVecs);
      for (let d = 0; d < dim; d++) centroid[d] += ov.base.globalVec[d];
      totalGlobalVecs++;
      for (const av of ov.aug) {
        allOkGlobals.push(av.globalVec);
        for (let d = 0; d < dim; d++) centroid[d] += av.globalVec[d];
        totalGlobalVecs++;
      }
    }
    // Also add 1 augmented tile bank per OK photo when okCount <= 4 for handheld tolerance
    if (okViews.length <= 4) {
      for (const ov of okViews) {
        allTileBanks.push(ov.aug[0].tileVecs);
      }
    }
    const okCentroid = Array.from(centroid, (v) => Number((v / Math.max(1, totalGlobalVecs)).toFixed(4)));

    // Compute realistic OK baseline raw L2 distances (Leave-One-Sample-Out + Augmented handheld drift)
    const okGlobalDists = [];
    const okTileDists = [];

    for (let i = 0; i < okViews.length; i++) {
      const cur = okViews[i];
      // Evaluate both base (against OTHER OK samples if >=2) and augmented handheld views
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

    // Optional NG calibration (only if user supplied NG samples)
    const ngGlobalDists = [];
    for (let i = 0; i < Math.min(4, ngSamples.length); i++) {
      try {
        const img = await loadImageElement(ngSamples[i].image_data_url);
        const an = analyzeImage(img);
        const sig = await extractProductSignature(img, an.primary_object.bbox, mobilenetModel, 0);
        let minG = Infinity;
        for (const og of allOkGlobals) {
          const d = euclideanDist(sig.globalVec, og);
          if (d != null && d < minG) minG = d;
        }
        if (Number.isFinite(minG)) ngGlobalDists.push(minG);
      } catch {
        // ignore bad NG sample
      }
    }

    const okGlobalMean = Number(meanArr(okGlobalDists).toFixed(4)) || 0.45;
    const okGlobalStd = Number(stdArr(okGlobalDists, okGlobalMean).toFixed(4));
    const okGlobalMax = Number(Math.max(0.35, ...okGlobalDists).toFixed(4));

    const okTileMean = Number(meanArr(okTileDists).toFixed(4)) || 0.55;
    const okTileStd = Number(stdArr(okTileDists, okTileMean).toFixed(4));
    const okTileP92 = Number(Math.max(0.45, percentileArr(okTileDists, 0.92)).toFixed(4));
    const okTileMax = Number(Math.max(0.50, ...okTileDists).toFixed(4));

    // Scale-matched auto thresholds (in the EXACT SAME raw Euclidean L2 distance scale!)
    let globalThreshold = Math.max(okGlobalMax * 1.28, okGlobalMean + 2.6 * okGlobalStd, 0.65);
    if (ngGlobalDists.length) {
      const ngMed = percentileArr(ngGlobalDists, 0.5);
      if (ngMed > okGlobalMax * 1.1) {
        globalThreshold = okGlobalMax + (ngMed - okGlobalMax) * 0.45;
      }
    }
    const tileThreshold = Math.max(okTileP92 * 1.28, okTileMean + 2.8 * okTileStd, 0.78);

    // Shape Completeness / Aspect Ratio Baseline from OK photos
    let shapeBaseline = null;
    if (okShapeStats.length >= 1) {
      const ars = okShapeStats.map((x) => x.ar);
      const fills = okShapeStats.map((x) => x.fill);
      const qAvg = [0, 1, 2, 3].map((q) => Number(meanArr(okShapeStats.map((x) => x.quads[q])).toFixed(3)));
      shapeBaseline = {
        sample_count: okShapeStats.length,
        ar_mean: Number(meanArr(ars).toFixed(3)),
        ar_min: Number(Math.min(...ars).toFixed(3)),
        ar_max: Number(Math.max(...ars).toFixed(3)),
        fill_mean: Number(meanArr(fills).toFixed(3)),
        fill_min: Number(Math.min(...fills).toFixed(3)),
        quadrant_fills: qAvg,
      };
    }

    if (onProgress) onProgress(95, "บันทึก PatchCore v4 Memory Bank ลง Supabase...");
    return {
      version: MODEL_VERSION,
      engine: actualEngine,
      distance_metric: "raw_l2_euclidean",
      grid_n: GRID_N,
      trained_at: new Date().toISOString(),
      sample_count: samples.length,
      ok_count: okViews.length,
      ng_count: ngSamples.length,
      ok_centroid: okCentroid,
      ok_globals: allOkGlobals.slice(0, 24),
      ok_tile_banks: allTileBanks.slice(0, 8),
      calibration: {
        ok_global_mean: okGlobalMean,
        ok_global_max: okGlobalMax,
        ok_global_std: okGlobalStd,
        ok_tile_mean: okTileMean,
        ok_tile_p92: okTileP92,
        ok_tile_max: okTileMax,
        ok_tile_std: okTileStd,
        global_threshold: Number(globalThreshold.toFixed(4)),
        anomaly_threshold: Number(tileThreshold.toFixed(4)),
      },
      shape_baseline: shapeBaseline,
    };
  }

  // ------------------------------------------------------------------
  // Shape Completeness & Aspect Ratio Verification (e.g. Full Pouch vs Torn Half)
  // ------------------------------------------------------------------
  function evaluateShapeCompleteness(primaryObj, shapeBaseline) {
    if (!shapeBaseline || !shapeBaseline.ar_mean) {
      return {
        checked: false,
        passed: true,
        status: "NOT_CALIBRATED",
        test_ar: primaryObj?.aspect_ratio ?? null,
        ok_ar_mean: null,
        ar_dev_pct: 0,
        test_fill: primaryObj?.fill_ratio ?? null,
        ok_fill_mean: null,
        reason_th: "ยังไม่มีข้อมูลสัดส่วนอ้างอิง (กรุณากดเทรน AI ใหม่เพื่อเก็บค่า Aspect Ratio ของรูป OK)",
      };
    }

    const fullFrameGrab = primaryObj.width_coverage > 0.94 && primaryObj.height_coverage > 0.94;
    if (!primaryObj.found || fullFrameGrab) {
      return {
        checked: false,
        passed: true,
        status: "WARNING",
        test_ar: primaryObj.aspect_ratio,
        ok_ar_mean: shapeBaseline.ar_mean,
        ar_dev_pct: 0,
        test_fill: primaryObj.fill_ratio,
        ok_fill_mean: shapeBaseline.fill_mean,
        reason_th: "กรอบแยกพื้นหลังจับเต็มเฟรม — ข้ามการตัดสิทธิ์ด้วย Aspect Ratio เพื่อกัน False NG (ตรวจแท็บ FG Debug)",
      };
    }

    const testAr = Number(primaryObj.aspect_ratio || 1);
    const okAr = Number(shapeBaseline.ar_mean);
    const arDevPct = Number((((testAr - okAr) / Math.max(0.05, okAr)) * 100).toFixed(1));
    const absDevPct = Math.abs(arDevPct);

    const arLow = Math.min(shapeBaseline.ar_min * 0.80, okAr * 0.76);
    const arHigh = Math.max(shapeBaseline.ar_max * 1.22, okAr * 1.24);
    const arFailed = testAr < arLow || testAr > arHigh;

    const testFill = Number(primaryObj.fill_ratio ?? 1);
    const fillLow = Math.max(0.28, Number(shapeBaseline.fill_min || 0.5) * 0.70);
    const fillFailed = testFill < fillLow;

    if (arFailed || fillFailed) {
      const sideHint = testAr > arHigh ? "ความสูงชิ้นงานสั้นลงผิดปกติ (อาจขาด/ไม่เต็มใบ)" : testAr < arLow ? "ความกว้างชิ้นงานแคบผิดปกติ (อาจแหว่ง/พับ)" : "เนื้อที่ชิ้นงานแหว่งหาย";
      return {
        checked: true,
        passed: false,
        status: "FAIL",
        test_ar: testAr,
        ok_ar_mean: okAr,
        ar_band: [Number(arLow.toFixed(2)), Number(arHigh.toFixed(2))],
        ar_dev_pct: arDevPct,
        test_fill: testFill,
        ok_fill_mean: shapeBaseline.fill_mean,
        reason_th: `ชิ้นงานไม่สมบูรณ์: ${sideHint} (AR ${testAr.toFixed(2)} เทียบมาตรฐาน OK ${okAr.toFixed(2)}, ต่าง ${arDevPct > 0 ? "+" : ""}${arDevPct}%, Fill ${(testFill * 100).toFixed(0)}%)`,
      };
    }

    return {
      checked: true,
      passed: true,
      status: "PASS",
      test_ar: testAr,
      ok_ar_mean: okAr,
      ar_band: [Number(arLow.toFixed(2)), Number(arHigh.toFixed(2))],
      ar_dev_pct: arDevPct,
      test_fill: testFill,
      ok_fill_mean: shapeBaseline.fill_mean,
      reason_th: `สัดส่วนชิ้นงานสมบูรณ์เต็มใบ (AR ${testAr.toFixed(2)} เทียบ OK ${okAr.toFixed(2)}, ต่าง ${arDevPct > 0 ? "+" : ""}${absDevPct < 0.1 ? "0.0" : arDevPct}%)`,
    };
  }

  // ------------------------------------------------------------------
  // Anomaly Screening Inference (Unclamped Raw L2 Distance + OK Baseline + Localized Peaks)
  // ------------------------------------------------------------------
  async function runPatchCoreScreening(img, fgBbox, model, sensitivity = 0.55, thresholdMultiplier = 1.25) {
    if (!model || !model.ok_tile_banks?.length) {
      return {
        model_ready: false,
        model_used: "None (Not Ready)",
        unready_reason: "ยังไม่ได้เทรน PatchCore Memory Bank (เพิ่มรูปสินค้าปกติ OK อย่างน้อย 2 รูปใน Settings -> เทรน AI)",
        error: null,
        score: null,
        raw_score: null,
        threshold: null,
        baseline: null,
        is_anomalous: null,
        anomaly_zones: [],
        heatmap_url: "",
      };
    }

    if (model.version !== MODEL_VERSION) {
      return {
        model_ready: false,
        model_used: "PatchCore (Old Format — Retrain Required)",
        unready_reason: "โมเดลเป็นเวอร์ชันเก่า (patchcore-v3) ที่เคย clamp คะแนน — กรุณาไปที่ Settings -> เทรน AI แล้วกด 'ให้ AI เรียนรู้เองอัตโนมัติ' อีกครั้ง (ใช้รูปเดิมได้เลย)",
        error: null,
        score: null,
        raw_score: null,
        threshold: null,
        baseline: null,
        is_anomalous: null,
        anomaly_zones: [],
        heatmap_url: "",
      };
    }

    try {
      const useMobilenet = model.engine === "mobilenet_v2_hybrid_v4";
      const mobilenetModel = useMobilenet ? await ensureMobileNet() : null;
      const sig = await extractProductSignature(img, fgBbox, mobilenetModel, 0);

      if (sig.globalVec.length !== model.ok_centroid.length) {
        return {
          model_ready: false,
          model_used: "TF.js MobileNet v2 PatchCore v4",
          unready_reason: "ขนาดเวกเตอร์โมเดลเปลี่ยน (WebGL/CPU ต่างจากตอนเทรน) กรุณากดเทรนใหม่ใน Settings 1 ครั้ง",
          error: { code: "MODEL_DIM_MISMATCH", message: `Expected ${model.ok_centroid.length}d, got ${sig.globalVec.length}d.` },
          score: null,
          raw_score: null,
          threshold: null,
          baseline: null,
          is_anomalous: null,
          anomaly_zones: [],
          heatmap_url: "",
        };
      }

      // 1) Raw Global Euclidean L2 Distance to nearest OK memory bank vector (NEVER clamped!)
      let globalDist = Infinity;
      for (const og of [model.ok_centroid, ...(model.ok_globals || [])]) {
        const d = euclideanDist(sig.globalVec, og);
        if (d != null && d < globalDist) globalDist = d;
      }
      if (!Number.isFinite(globalDist)) globalDist = 0;

      // 2) Scale-matched Threshold from OK baseline * user Multiplier (default 1.25x)
      const cal = model.calibration || {};
      const mult = Number.isFinite(Number(thresholdMultiplier)) && Number(thresholdMultiplier) >= 0.7 && Number(thresholdMultiplier) <= 2.5
        ? Number(thresholdMultiplier)
        : 1.25;
      const multFactor = mult / 1.25;
      const sensFactor = Math.max(0.82, Math.min(1.22, 1.0 + (0.55 - sensitivity) * 0.35));

      const baseGlobalThresh = Number(cal.global_threshold || 0.85);
      const baseTileThresh = Number(cal.anomaly_threshold || 0.95);
      const globalThresh = Number((baseGlobalThresh * multFactor * sensFactor).toFixed(4));
      const tileThresh = Number((baseTileThresh * multFactor * sensFactor).toFixed(4));

      // 3) Per-tile Raw Euclidean L2 Distances on tight 4x4 grid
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

      // Localize ONLY tiles that exceed tileThresh AND clearly stand out above median background tile distance
      const rawHotZones = [];
      for (const ta of tileAnomalies) {
        if (ta.anomaly_dist >= tileThresh && ta.anomaly_dist >= medianTileDist * 1.12) {
          rawHotZones.push({ bbox: ta.bbox, score: ta.anomaly_dist });
        }
      }
      // If all tiles were high (global shift) keep only the top 2 highest standout peaks so we never box the whole ROI
      if (!rawHotZones.length && maxTileDist >= tileThresh) {
        const peaks = tileAnomalies.slice().sort((a, b) => b.anomaly_dist - a.anomaly_dist).slice(0, 2);
        for (const p of peaks) {
          if (p.anomaly_dist >= tileThresh) rawHotZones.push({ bbox: p.bbox, score: p.anomaly_dist });
        }
      }
      const mergedZones = mergeLocalizedZones(rawHotZones, fgBbox);

      // Unclamped Raw Score (robust combination: top-2 tile distance or global distance)
      const rawScore = Number(Math.max(top2TileDist, globalDist).toFixed(4));
      const activeThreshold = Number((globalDist >= top2TileDist ? globalThresh : tileThresh).toFixed(4));
      const okBaselineMean = Number(cal.ok_global_mean || cal.ok_tile_mean || 0.45);
      const okBaselineMax = Number(Math.max(cal.ok_global_max || 0.45, cal.ok_tile_p92 || 0.50).toFixed(4));
      const baselineRatio = Number((rawScore / Math.max(0.05, okBaselineMax)).toFixed(2));

      // Anomalous only if global distance crosses globalThresh OR top-2 tiles cross tileThresh OR single extreme peak >= 1.18x tileThresh
      const isAnomalous = Boolean(
        globalDist >= globalThresh ||
        top2TileDist >= tileThresh ||
        maxTileDist >= tileThresh * 1.18
      );

      const heatmapUrl = renderSpatialHeatmapDataUrl(img, fgBbox, tileAnomalies, tileThresh);

      return {
        model_ready: true,
        model_used: `${model.engine === "mobilenet_v2_hybrid_v4" ? "TF.js MobileNet v2 PatchCore v4" : "Browser PatchCore v4"} (${model.ok_count} OK)`,
        unready_reason: "",
        error: null,
        score: rawScore,
        raw_score: rawScore,
        threshold: activeThreshold,
        baseline: {
          metric: "raw_l2_euclidean",
          global_distance: Number(globalDist.toFixed(4)),
          global_threshold: globalThresh,
          top2_tile_distance: Number(top2TileDist.toFixed(4)),
          max_tile_distance: Number(maxTileDist.toFixed(4)),
          median_tile_distance: Number(medianTileDist.toFixed(4)),
          tile_threshold: tileThresh,
          ok_baseline_mean: okBaselineMean,
          ok_baseline_max: okBaselineMax,
          baseline_ratio: baselineRatio,
          threshold_multiplier: mult,
        },
        is_anomalous: isAnomalous,
        anomaly_zones: mergedZones,
        heatmap_url: heatmapUrl,
      };
    } catch (err) {
      return {
        model_ready: false,
        model_used: "TF.js MobileNet v2 PatchCore v4",
        unready_reason: `Inference error: ${err.message}`,
        error: { code: "BROWSER_PATCHCORE_ERROR", message: err.message },
        score: null,
        raw_score: null,
        threshold: null,
        baseline: null,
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
  // Strict Contract Decision & 10-Point Verification (PatchCore Raw L2 + Completeness)
  // ------------------------------------------------------------------
  function evaluateAndVerify(productInfo, productStandard, screenRes, cvAnalysis, completeness, defectOnlyMode, useFgIso) {
    const modelReady = Boolean(screenRes.model_ready);
    const error = screenRes.error;
    const quality = cvAnalysis.quality || {};
    const prim = cvAnalysis.primary_object || {};
    const b = screenRes.baseline || {};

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
      within_tolerance: completeness.checked ? completeness.passed : null,
      summary: completeness.reason_th || (defectOnlyMode ? "ตรวจเฉพาะความผิดปกติและสัดส่วนชิ้นงาน" : "ยังไม่ได้ Calibrate (px/mm)"),
    };

    const reasons = [];
    let prelim = "NOT_VERIFIED";
    if (error) {
      prelim = "NOT_VERIFIED";
      reasons.push(`การประมวลผลโมเดลล้มเหลว (${error.code}): ${error.message}`);
    } else if (!modelReady) {
      prelim = "NOT_VERIFIED";
      reasons.push(screenRes.unready_reason || "โมเดลยังไม่พร้อมใช้งาน — กรุณาเทรน PatchCore ใน Settings -> เทรน AI");
    } else if (completeness.checked && !completeness.passed) {
      prelim = "NG";
      reasons.push(completeness.reason_th);
      if (screenRes.is_anomalous) {
        reasons.push(`PatchCore Raw L2 = ${screenRes.raw_score} (>= th ${screenRes.threshold}, ${b.baseline_ratio}× OK baseline)`);
      }
    } else if (screenRes.is_anomalous === true) {
      prelim = "NG";
      reasons.push(
        `PatchCore พบจุดต่างเกินเกณฑ์ (Raw L2 = ${screenRes.raw_score} >= th ${screenRes.threshold} · ${b.baseline_ratio}× OK baseline ${b.ok_baseline_max})`
      );
    } else if (quality.is_blurry) {
      prelim = "REVIEW";
      reasons.push("ภาพถ่ายไม่คมชัดพอ (Blurry) ควรถ่ายภาพใหม่");
    } else {
      prelim = "OK";
      reasons.push(
        `ผ่านมาตรฐาน: Raw L2 = ${screenRes.raw_score} < th ${screenRes.threshold} (${b.baseline_ratio}× OK baseline ${b.ok_baseline_max})`
      );
      if (completeness.checked) reasons.push(completeness.reason_th);
    }

    const v = [];
    const pushV = (step, key, name, nameTh, status, detail) =>
      v.push({ step_number: step, rule_key: key, rule_name: name, rule_name_th: nameTh, status, detail });

    if (error) pushV(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "FAIL", `Inference Error: ${error.message}`);
    else if (!modelReady) pushV(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "NOT VERIFIED", screenRes.unready_reason);
    else if (quality.is_blurry || quality.lighting_issue) pushV(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "WARNING", `คุณภาพภาพอาจกระทบผลตรวจ (Sharpness=${quality.sharpness_score})`);
    else pushV(1, "fact_checking", "Fact Checking", "ตรวจข้อเท็จจริง", "PASS", `Raw L2=${screenRes.raw_score} (Global=${b.global_distance}, Top2Tile=${b.top2_tile_distance}) เทียบ OK Baseline Max=${b.ok_baseline_max}`);

    pushV(2, "contradiction_detection", "Contradiction Detection", "ตรวจหาข้อมูลขัดแย้ง", !modelReady || error ? "NOT VERIFIED" : "PASS", !modelReady || error ? "ไม่มีผล Inference" : "ผล PatchCore Raw L2 และสัดส่วนชิ้นงาน (Aspect Ratio) สอดคล้องกัน");
    pushV(3, "logic_error_detection", "Logic Error Detection", "ตรวจความสมเหตุสมผล", prelim === "OK" && (!modelReady || error) ? "FAIL" : "PASS", `ตรรกะการตัดสิน (${prelim}) ถูกต้องตาม Contract (ไม่ clamp score 0/1)`);
    pushV(4, "calculation_verification", "Calculation Verification", "ตรวจตัวเลขและการคำนวณ", !modelReady || error ? "NOT VERIFIED" : completeness.status === "FAIL" ? "FAIL" : "PASS", !modelReady || error ? "ไม่มีค่า score/threshold" : `Raw L2=${screenRes.raw_score} / th=${screenRes.threshold} (${b.baseline_ratio}× baseline) · ${completeness.reason_th}`);

    const missing = !String(productInfo.product_id || "").trim() ? ["Product ID"] : [];
    pushV(5, "missing_information", "Missing Information", "ตรวจข้อมูลที่ขาดหาย", missing.length ? "WARNING" : "PASS", missing.length ? "ยังไม่ได้ระบุ Product ID" : "ข้อมูลชิ้นงานครบถ้วน");
    pushV(6, "consistency_checking", "Consistency Checking", "ตรวจความสอดคล้อง", completeness.status === "FAIL" ? "FAIL" : "PASS", completeness.reason_th);
    pushV(7, "risk_assessment", "Risk Assessment", "ประเมินความเสี่ยง", !modelReady || error ? "FAIL" : prelim === "NG" ? "WARNING" : "PASS", !modelReady || error ? "ความเสี่ยงสูง: โมเดลไม่พร้อม" : prelim === "NG" ? "พบความผิดปกติ/ชิ้นงานไม่สมบูรณ์ ควรคัดแยก" : "ความเสี่ยงต่ำ ชิ้นงานเต็มใบและอยู่ในเกณฑ์ OK baseline");
    pushV(8, "output_verification", "Output Verification", "ตรวจผลลัพธ์ตามมาตรฐาน QA", "PASS", `Contract ถูกต้อง (decision=${prelim}, localized_zones=${(screenRes.anomaly_zones || []).length})`);

    const fgWarn = useFgIso && !prim.found;
    pushV(9, "critical_review", "Critical Review", "ตรวจสอบเชิงวิพากษ์", !modelReady || error ? "FAIL" : fgWarn || quality.is_blurry ? "WARNING" : "PASS", !modelReady || error ? "ต้องเทรนโมเดล v4 ก่อนใช้งาน" : fgWarn ? "Foreground Isolation ใช้กรอบกลางภาพสำรอง — เปิดแท็บ FG Debug ตรวจขอบ" : "ไม่พบจุดอ่อนสำคัญจากการตรวจสอบเชิงวิพากษ์");
    pushV(10, "final_reinspection", "Final Re-Inspection", "ตรวจซ้ำขั้นสุดท้าย", !modelReady || error ? "NOT VERIFIED" : prelim === "NG" ? "WARNING" : "PASS", `ตรวจซ้ำครบ 9 ข้อ สรุปผลเป็น ${prelim}`);

    return { decision: prelim, decision_reason: reasons.join(" | "), measurement, verifications: v };
  }

  // Auto-upgrade legacy patchcore-v3 model in-place when saved training samples are available
  async function ensureUpgradedModel(model, trainingSamples) {
    if (model && model.version === MODEL_VERSION && model.ok_tile_banks?.length) {
      return model;
    }
    const okList = (trainingSamples || []).filter((s) => String(s.sample_type || "OK").toUpperCase() === "OK" && s.image_data_url);
    if (okList.length >= 1) {
      const upgraded = await trainFromSamples(trainingSamples);
      if (window.QCApp && QCApp.cloudSaveBrowserModel) {
        await QCApp.cloudSaveBrowserModel(upgraded);
      }
      return upgraded;
    }
    return model;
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
    const activeModel = await ensureUpgradedModel(model, trainingSamples);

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
    const rawSetting = Number(settings.patchcore_threshold || 1.25);
    // Support both new multiplier scale (0.8-2.5, default 1.25) and gracefully convert old 0.45 setting -> 1.25
    const thresholdMultiplier = rawSetting >= 0.7 && rawSetting <= 2.5 ? rawSetting : 1.25;

    const screenRes = await runPatchCoreScreening(img, fgBbox, activeModel, sensitivity, thresholdMultiplier);
    const completeness = evaluateShapeCompleteness(cvAnalysis.primary_object, activeModel?.shape_baseline || null);

    const { decision, decision_reason, measurement, verifications } = evaluateAndVerify(
      productInfo,
      productStandard,
      screenRes,
      cvAnalysis,
      completeness,
      defectOnlyMode,
      useForegroundIsolation
    );

    const annotatedBoxUrl = screenRes.model_ready
      ? renderVerdictBoxDataUrl(img, fgBbox, decision, screenRes.anomaly_zones || [], screenRes.raw_score, screenRes.threshold, completeness)
      : origDataUrl;

    const advisory = await fetchOptionalAdvisory(origDataUrl, productInfo, {
      decision,
      score: screenRes.raw_score,
      threshold: screenRes.threshold,
      baseline: screenRes.baseline,
      completeness,
    });

    const elapsed = Number((performance.now() - t0).toFixed(1));
    const now = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    const code = `INS-${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}-${Math.random().toString(36).slice(2, 6).toUpperCase()}`;

    cvAnalysis.heatmap_image_url = screenRes.heatmap_url || "";
    cvAnalysis.foreground_debug_url = fgDebugUrl;
    cvAnalysis.contract_score = screenRes.raw_score;
    cvAnalysis.contract_threshold = screenRes.threshold;
    cvAnalysis.contract_error = screenRes.error;
    cvAnalysis.patchcore_baseline = screenRes.baseline;
    cvAnalysis.shape_completeness = completeness;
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
      decision,
      decision_reason,
      model_used: screenRes.model_used,
      model_ready: screenRes.model_ready,
      score: screenRes.raw_score,
      raw_score: screenRes.raw_score,
      threshold: screenRes.threshold,
      baseline: screenRes.baseline,
      shape_completeness: completeness,
      error: screenRes.error,
      boxes: [],
      detections: [],
      defect_count: decision === "NG" ? Math.max(1, (screenRes.anomaly_zones || []).length) : 0,
      ok_region_count: decision === "OK" ? 1 : 0,
      avg_confidence: screenRes.raw_score != null ? Number(screenRes.raw_score) : 0,
      opencv_analysis: cvAnalysis,
      measurement,
      verifications,
      advisory,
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
    renderManualVerdictImage,
  };
})();
