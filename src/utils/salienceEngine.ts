export type SalienceRule = 'uniform' | 'attention' | 'perturbation' | 'hybrid';
export type ModalityMode = 'standard' | 'vision_only';

export interface CreditAssignmentMetrics {
  roiAttentionMass: number;
  backgroundLeakage: number;
  roiPrecisionAtR: number;
  activePatchCount: number;
  activeTokenPct: number;
  computeSavingsPct: number;
  modalityShortcutRisk: number;
  occludedRoiFraction: number;
  predictedConfidenceDropPct: number;
}

export function normalizeMinMax(values: readonly number[]): number[] {
  if (values.length === 0) return [];
  let min = Infinity;
  let max = -Infinity;
  for (const v of values) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  const span = max - min;
  if (span < 1e-8) {
    return values.map(() => 1 / values.length);
  }
  return values.map((v) => (v - min) / span);
}

export function combineSalienceScores(
  attnScores: readonly number[],
  perturbScores: readonly number[],
  rule: SalienceRule,
  occludedIndices: ReadonlySet<number> = new Set(),
): number[] {
  const n = Math.max(attnScores.length, perturbScores.length);
  if (n === 0) return [];

  let base: number[];
  if (rule === 'uniform') {
    base = Array.from({length: n}, () => 1.0);
  } else if (rule === 'attention') {
    base = normalizeMinMax(attnScores);
  } else if (rule === 'perturbation') {
    base = normalizeMinMax(perturbScores);
  } else {
    const normA = normalizeMinMax(attnScores);
    const normP = normalizeMinMax(perturbScores);
    base = normA.map((a, i) => 0.5 * a + 0.5 * (normP[i] ?? 0));
    base = normalizeMinMax(base);
  }

  if (occludedIndices.size === 0 || rule === 'uniform') {
    return base;
  }

  return base.map((val, idx) => (occludedIndices.has(idx) ? 0 : val));
}

export function buildTopKWeights(
  scores: readonly number[],
  topKRatio: number,
  temperature: number,
  rule: SalienceRule,
): number[] {
  const n = scores.length;
  if (n === 0) return [];
  if (rule === 'uniform') {
    return Array.from({length: n}, () => 1 / n);
  }

  const clampedRatio = Math.max(0.05, Math.min(1, topKRatio));
  const clampedTemp = Math.max(0.1, temperature);
  const k = Math.max(1, Math.min(n, Math.ceil(n * clampedRatio)));

  const ranked = scores
    .map((score, idx) => ({score, idx}))
    .sort((a, b) => b.score - a.score);

  const kept = ranked.slice(0, k);
  const maxLogit = Math.max(...kept.map((item) => item.score / clampedTemp));
  const exps = kept.map((item) => ({
    idx: item.idx,
    exp: Math.exp(item.score / clampedTemp - maxLogit),
  }));
  const denom = exps.reduce((acc, item) => acc + item.exp, 0) || 1;

  const weights = Array.from({length: n}, () => 0);
  for (const item of exps) {
    weights[item.idx] = item.exp / denom;
  }
  return weights;
}

export function computeCreditAssignmentMetrics(
  weights: readonly number[],
  roiMask: readonly number[],
  rule: SalienceRule,
  modalityMode: ModalityMode,
  occludedIndices: ReadonlySet<number> = new Set(),
  perturbScores: readonly number[] = [],
): CreditAssignmentMetrics {
  const n = weights.length;
  if (n === 0 || roiMask.length !== n) {
    return {
      roiAttentionMass: 0,
      backgroundLeakage: 1,
      roiPrecisionAtR: 0,
      activePatchCount: 0,
      activeTokenPct: 0,
      computeSavingsPct: 0,
      modalityShortcutRisk: 1,
      occludedRoiFraction: 0,
      predictedConfidenceDropPct: 0,
    };
  }

  const totalW = weights.reduce((acc, w) => acc + w, 0) || 1;
  let roiMass = 0;
  let activeCount = 0;
  let roiTotal = 0;
  let occludedRoi = 0;

  for (let i = 0; i < n; i++) {
    if (weights[i] > 1e-6) activeCount += 1;
    if (roiMask[i] === 1) {
      roiTotal += 1;
      roiMass += weights[i];
      if (occludedIndices.has(i)) occludedRoi += 1;
    }
  }

  roiMass = roiMass / totalW;
  const backgroundLeakage = Math.max(0, 1 - roiMass);
  const roiCount = Math.max(roiTotal, 1);
  const topRIndices = weights
    .map((w, idx) => ({w, idx}))
    .sort((a, b) => b.w - a.w)
    .slice(0, roiCount);

  const hits = topRIndices.filter((item) => roiMask[item.idx] === 1).length;
  const roiPrecisionAtR = hits / roiCount;

  const activeTokenPct = (activeCount / n) * 100;
  const computeSavingsPct = rule === 'uniform' ? 0 : Math.max(0, 100 - activeTokenPct);

  // Vision-only mode increases shortcut penalty when background leakage is high
  const modalityPenalty = modalityMode === 'vision_only' ? 1.15 : 0.85;
  const rawRisk = Math.min(1, Math.max(0.04, backgroundLeakage * 0.78 * modalityPenalty));

  const occludedRoiFraction = occludedRoi / roiCount;
  let perturbDropSum = 0;
  if (perturbScores.length === n) {
    const maxPerturbTotal = perturbScores.reduce((acc, p, idx) => acc + (roiMask[idx] === 1 ? p : 0), 0) || 1;
    for (const idx of occludedIndices) {
      perturbDropSum += perturbScores[idx] ?? 0;
    }
    perturbDropSum = Math.min(100, (perturbDropSum / maxPerturbTotal) * 84);
  }

  return {
    roiAttentionMass: Number(roiMass.toFixed(4)),
    backgroundLeakage: Number(backgroundLeakage.toFixed(4)),
    roiPrecisionAtR: Number(roiPrecisionAtR.toFixed(4)),
    activePatchCount: activeCount,
    activeTokenPct: Number(activeTokenPct.toFixed(1)),
    computeSavingsPct: Number(computeSavingsPct.toFixed(1)),
    modalityShortcutRisk: Number(rawRisk.toFixed(3)),
    occludedRoiFraction: Number(occludedRoiFraction.toFixed(3)),
    predictedConfidenceDropPct: Number(perturbDropSum.toFixed(1)),
  };
}
