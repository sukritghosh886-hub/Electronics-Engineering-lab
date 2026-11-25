import {normalizeMinMax} from './salienceEngine';

export interface AnalyzedPatchGrid {
  attnScores: number[];
  perturbScores: number[];
  roiMask: number[];
  foregroundPatchCount: number;
}

/**
 * Compute per-patch visual salience scores directly from an RGBA pixel buffer.
 * Captures ink density, local gradient energy, and high-frequency label transitions
 * across a cols x rows (default 12x12 = 144) patch grid.
 */
export function analyzePatchGridFromRgba(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  cols = 12,
  rows = 12,
): AnalyzedPatchGrid {
  const totalPatches = cols * rows;
  if (width <= 0 || height <= 0 || rgba.length < width * height * 4) {
    return {
      attnScores: Array.from({length: totalPatches}, () => 0),
      perturbScores: Array.from({length: totalPatches}, () => 0),
      roiMask: Array.from({length: totalPatches}, () => 0),
      foregroundPatchCount: 0,
    };
  }

  // Compute grayscale luminance and estimate background brightness via border pixels
  const luma = new Float32Array(width * height);
  let borderSum = 0;
  let borderCount = 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const p = (y * width + x) * 4;
      const a = rgba[p + 3] / 255;
      // Composite transparent pixels over crisp white background
      const r = rgba[p] * a + 255 * (1 - a);
      const g = rgba[p + 1] * a + 255 * (1 - a);
      const b = rgba[p + 2] * a + 255 * (1 - a);
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      const idx = y * width + x;
      luma[idx] = lum;
      if (x === 0 || x === width - 1 || y === 0 || y === height - 1) {
        borderSum += lum;
        borderCount += 1;
      }
    }
  }

  const bgLuminance = borderCount > 0 ? borderSum / borderCount : 255;

  const rawAttn: number[] = [];
  const rawPerturb: number[] = [];
  const inkRatios: number[] = [];

  for (let r = 0; r < rows; r++) {
    const y0 = Math.floor((r * height) / rows);
    const y1 = Math.max(y0 + 1, Math.floor(((r + 1) * height) / rows));

    for (let c = 0; c < cols; c++) {
      const x0 = Math.floor((c * width) / cols);
      const x1 = Math.max(x0 + 1, Math.floor(((c + 1) * width) / cols));

      let contrastSum = 0;
      let edgeSum = 0;
      let transitions = 0;
      let inkPixels = 0;
      let count = 0;

      for (let y = y0; y < y1; y++) {
        let prevInk = false;
        for (let x = x0; x < x1; x++) {
          const idx = y * width + x;
          const lum = luma[idx];
          const diffFromBg = Math.abs(lum - bgLuminance);
          const isInk = diffFromBg > 28;
          if (isInk) inkPixels += 1;
          if (x > x0 && isInk !== prevInk) {
            transitions += 1;
          }
          prevInk = isInk;

          const gx = x + 1 < width ? Math.abs(lum - luma[idx + 1]) : 0;
          const gy = y + 1 < height ? Math.abs(lum - luma[idx + width]) : 0;
          edgeSum += gx + gy;
          contrastSum += diffFromBg;
          count += 1;
        }
      }

      const denom = Math.max(count, 1);
      const inkRatio = inkPixels / denom;
      const meanContrast = contrastSum / (denom * 255);
      const meanEdge = edgeSum / (denom * 255);
      const transitionDensity = transitions / denom;

      // Circuit labels & junctions have dense multi-stroke transitions + high gradient energy
      const attnVal = 0.45 * meanEdge + 0.35 * transitionDensity + 0.2 * meanContrast;
      const perturbVal = 0.55 * transitionDensity + 0.35 * meanEdge + 0.1 * inkRatio;

      inkRatios.push(inkRatio);
      rawAttn.push(attnVal);
      rawPerturb.push(perturbVal);
    }
  }

  const attnScores = normalizeMinMax(rawAttn).map((v) => Number(v.toFixed(3)));
  const perturbScores = normalizeMinMax(rawPerturb).map((v) => Number(v.toFixed(3)));

  // Identify causal ROI patches as top salient component/label patches with real ink presence
  const combined = attnScores.map((a, i) => 0.5 * a + 0.5 * perturbScores[i]);
  const rankedIndices = combined
    .map((score, idx) => ({score, idx, ink: inkRatios[idx]}))
    .filter((item) => item.ink > 0.015 || item.score > 0.4)
    .sort((a, b) => b.score - a.score);

  const roiTargetCount = Math.min(28, Math.max(8, Math.round(rankedIndices.length * 0.45)));
  const roiSet = new Set(rankedIndices.slice(0, roiTargetCount).map((item) => item.idx));
  const roiMask = Array.from({length: totalPatches}, (_, idx) => (roiSet.has(idx) ? 1 : 0));
  const foregroundPatchCount = inkRatios.filter((r) => r > 0.015).length;

  return {
    attnScores,
    perturbScores,
    roiMask,
    foregroundPatchCount,
  };
}

/**
 * Browser helper: load an image Data URL onto an offscreen 240x180 white-padded canvas
 * matching the 4:3 object-contain stage, then extract 12x12 patch salience vectors.
 */
export async function analyzeCircuitImageDataUrl(
  dataUrl: string,
): Promise<AnalyzedPatchGrid> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const targetW = 240;
      const targetH = 180;
      const canvas = document.createElement('canvas');
      canvas.width = targetW;
      canvas.height = targetH;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        reject(new Error('Canvas 2D context unavailable'));
        return;
      }

      ctx.fillStyle = '#FFFFFF';
      ctx.fillRect(0, 0, targetW, targetH);

      const scale = Math.min(targetW / img.width, targetH / img.height);
      const drawW = img.width * scale;
      const drawH = img.height * scale;
      const dx = (targetW - drawW) / 2;
      const dy = (targetH - drawH) / 2;
      ctx.drawImage(img, dx, dy, drawW, drawH);

      const imageData = ctx.getImageData(0, 0, targetW, targetH);
      resolve(analyzePatchGridFromRgba(imageData.data, targetW, targetH, 12, 12));
    };
    img.onerror = () => reject(new Error('Failed to decode uploaded image'));
    img.src = dataUrl;
  });
}
