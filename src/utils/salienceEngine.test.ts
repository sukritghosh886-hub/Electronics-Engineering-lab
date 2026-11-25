import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildTopKWeights,
  combineSalienceScores,
  computeCreditAssignmentMetrics,
  normalizeMinMax,
} from './salienceEngine';

test('normalizeMinMax scales values cleanly into [0, 1]', () => {
  const normed = normalizeMinMax([2, 6, 10]);
  assert.deepEqual(normed, [0, 0.5, 1]);
});

test('buildTopKWeights prunes background tokens and sums to 1.0', () => {
  const scores = [0.05, 0.92, 0.84, 0.1, 0.02, 0.12];
  const weights = buildTopKWeights(scores, 0.33, 0.5, 'hybrid');
  const active = weights.filter((w) => w > 0);
  assert.equal(active.length, 2);
  assert.ok(weights[1] > weights[2]);
  const sum = weights.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-6);
});

test('uniform baseline allocates identical weights across all patches', () => {
  const scores = [0.1, 0.9, 0.3, 0.7];
  const weights = buildTopKWeights(scores, 0.25, 0.5, 'uniform');
  for (const w of weights) {
    assert.ok(Math.abs(w - 0.25) < 1e-6);
  }
});

test('salient-token KD outperforms uniform baseline on ROI credit assignment', () => {
  const attn = [0.05, 0.9, 0.85, 0.08, 0.02, 0.04];
  const perturb = [0.04, 0.95, 0.8, 0.05, 0.01, 0.03];
  const roiMask = [0, 1, 1, 0, 0, 0];

  const scoresUni = combineSalienceScores(attn, perturb, 'uniform');
  const wUni = buildTopKWeights(scoresUni, 1.0, 1.0, 'uniform');
  const mUni = computeCreditAssignmentMetrics(wUni, roiMask, 'uniform', 'vision_only');

  const scoresSal = combineSalienceScores(attn, perturb, 'hybrid');
  const wSal = buildTopKWeights(scoresSal, 0.33, 0.5, 'hybrid');
  const mSal = computeCreditAssignmentMetrics(wSal, roiMask, 'hybrid', 'vision_only');

  assert.ok(mSal.roiAttentionMass > mUni.roiAttentionMass);
  assert.ok(mSal.backgroundLeakage < mUni.backgroundLeakage);
  assert.ok(mSal.modalityShortcutRisk < mUni.modalityShortcutRisk);
  assert.equal(mSal.computeSavingsPct > 60, true);
});

test('occluding ROI patches increases occludedRoiFraction and confidence drop', () => {
  const attn = [0.05, 0.9, 0.85, 0.08, 0.02, 0.04];
  const perturb = [0.04, 0.95, 0.8, 0.05, 0.01, 0.03];
  const roiMask = [0, 1, 1, 0, 0, 0];
  const occluded = new Set<number>([1]);

  const scores = combineSalienceScores(attn, perturb, 'hybrid', occluded);
  assert.equal(scores[1], 0);
  const w = buildTopKWeights(scores, 0.33, 0.5, 'hybrid');
  const metrics = computeCreditAssignmentMetrics(w, roiMask, 'hybrid', 'vision_only', occluded, perturb);

  assert.equal(metrics.occludedRoiFraction, 0.5);
  assert.ok(metrics.predictedConfidenceDropPct > 30);
});
