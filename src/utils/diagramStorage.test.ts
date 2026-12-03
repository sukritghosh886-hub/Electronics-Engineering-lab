import test from 'node:test';
import assert from 'node:assert/strict';
import {VISUAL_STIMULI} from '../data/researchData';
import {
  DEFAULT_WORKSPACE_CONFIG,
  SavedDiagram,
  isSafeImageSource,
  sanitizeDiagram,
  sanitizeWorkspaceConfig,
} from '../types/diagrams';
import {mergeBuiltInAndSavedDiagrams} from './diagramStorage';

function makeValidDiagram(id = 'custom_gpu_1'): SavedDiagram {
  const scores = Array.from({length: 144}, (_, i) => (i === 42 ? 0.95 : 0.05));
  const roi = Array.from({length: 144}, (_, i) => (i === 42 ? 1 : 0));
  return {
    id,
    title: 'Custom GPU Block Diagram',
    dataset: 'Saved User Diagram',
    subject: 'GPU Architecture',
    description: '8 SM cluster layout',
    connections: 'Host -> L2 -> FB',
    imagePath: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=',
    questionStandard: 'Count SM clusters',
    questionVisionOnly: '[Vision-Only] Count SM clusters',
    options: [],
    goldAnswer: '8',
    reasoningSteps: [
      {
        step: 1,
        label: 'Check SM grid',
        detail: '8 parallel blocks',
        anchorPatches: [42],
      },
    ],
    attnScores: scores,
    perturbScores: scores,
    roiMask: roi,
    createdAt: '2026-12-01T00:00:00.000Z',
    updatedAt: '2026-12-01T00:00:00.000Z',
  };
}

test('isSafeImageSource blocks unsafe schemes and path traversal', () => {
  assert.equal(isSafeImageSource('/assets/aistudio/sample.png'), true);
  assert.equal(isSafeImageSource('/src/assets/images/circuit.jpg'), true);
  assert.equal(
    isSafeImageSource('data:image/png;base64,AAAA'),
    true,
  );
  assert.equal(isSafeImageSource('javascript:alert(1)'), false);
  assert.equal(isSafeImageSource('/assets/../etc/passwd'), false);
});

test('sanitizeDiagram rejects corrupted arrays or invalid IDs and preserves valid diagrams', () => {
  const valid = makeValidDiagram();
  const parsed = sanitizeDiagram(valid);
  assert.ok(parsed);
  assert.equal(parsed.title, 'Custom GPU Block Diagram');
  assert.equal(parsed.connections, 'Host -> L2 -> FB');

  // Corrupt array length
  assert.equal(sanitizeDiagram({...valid, attnScores: [0.1, 0.2]}), null);
  // Path traversal id
  assert.equal(sanitizeDiagram({...valid, id: '../bad'}), null);
});

test('sanitizeWorkspaceConfig clamps corrupted inputs back into valid bounds', () => {
  const sanitized = sanitizeWorkspaceConfig({
    selectedStimulusId: 'gpu_sm_arch',
    modalityMode: 'invalid_mode',
    rule: 'hybrid',
    topKRatio: 9.5,
    temperature: -2,
    overlayMode: 'topk',
    occludedPatchesByDiagram: {
      gpu_sm_arch: [12, 12, 999, -1, 45],
      '../bad': [1],
    },
    activeStepByDiagram: {
      gpu_sm_arch: 2,
    },
  });

  assert.equal(sanitized.selectedStimulusId, 'gpu_sm_arch');
  assert.equal(sanitized.modalityMode, DEFAULT_WORKSPACE_CONFIG.modalityMode);
  assert.equal(sanitized.topKRatio, 1.0);
  assert.equal(sanitized.temperature, 0.2);
  assert.equal(sanitized.overlayMode, 'topk');
  assert.deepEqual(sanitized.occludedPatchesByDiagram, {gpu_sm_arch: [12, 45]});
  assert.deepEqual(sanitized.activeStepByDiagram, {gpu_sm_arch: 2});
});

test('mergeBuiltInAndSavedDiagrams prioritizes custom diagrams and overlays built-in edits', () => {
  const custom = makeValidDiagram('gpu_custom_99');
  const builtInOverride = {
    ...VISUAL_STIMULI[0],
    title: 'Edited Wheatstone Bridge',
    description: 'Updated notes',
    createdAt: '2026-12-01T00:00:00.000Z',
    updatedAt: '2026-12-01T00:00:00.000Z',
  };

  const merged = mergeBuiltInAndSavedDiagrams(VISUAL_STIMULI, [
    custom,
    builtInOverride,
  ]);

  assert.equal(merged[0].id, 'gpu_custom_99');
  assert.equal(merged[1].id, VISUAL_STIMULI[0].id);
  assert.equal(merged[1].title, 'Edited Wheatstone Bridge');
  assert.equal(merged[1].description, 'Updated notes');
  // Verify newly added GPU & TTL stimuli exist in built-ins
  assert.ok(merged.some((d) => d.id === 'gpu_sm_arch'));
  assert.ok(merged.some((d) => d.id === 'ttl_sync_gen'));
});
