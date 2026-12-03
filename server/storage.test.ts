import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'fs/promises';
import os from 'os';
import path from 'path';
import {DiagramStorageService} from './storage';
import type {SavedDiagram} from '../src/types/diagrams';

function makeDiagram(id: string, title: string): SavedDiagram {
  const scores = Array.from({length: 144}, (_, i) => (i % 12 === 3 ? 0.85 : 0.04));
  const roi = Array.from({length: 144}, (_, i) => (i % 12 === 3 ? 1 : 0));
  return {
    id,
    title,
    dataset: 'Saved User Diagram',
    subject: 'GPU Architecture',
    description: 'Persistent GPU diagram test',
    connections: 'Host -> SM -> L2 -> FB',
    imagePath: '/assets/aistudio/IMG_66f52790-8d99-4676-a588-ce37ab4e1c2b_455ed2fc.png',
    questionStandard: 'How many SM columns?',
    questionVisionOnly: '[Vision-Only] Count SM columns.',
    options: [],
    goldAnswer: '8',
    reasoningSteps: [
      {
        step: 1,
        label: 'Inspect SM Row',
        detail: 'Verify 8 parallel SP/TF/L1 columns',
        anchorPatches: [50],
      },
    ],
    attnScores: scores,
    perturbScores: scores,
    roiMask: roi,
    createdAt: '2026-12-01T00:00:00.000Z',
    updatedAt: '2026-12-01T00:00:00.000Z',
  };
}

test('DiagramStorageService persists create, edit, delete, and workspace config across restarts', async () => {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'eel-storage-test-'));
  try {
    const service1 = new DiagramStorageService(tmpDir);
    const created = await service1.createOrReplaceDiagram(makeDiagram('gpu_1', 'Initial GPU'));
    assert.equal(created.title, 'Initial GPU');

    const updated = await service1.updateDiagram('gpu_1', {
      title: 'Updated GPU Diagram',
      connections: 'Host -> Input Assembler -> 8x SM',
    });
    assert.ok(updated);
    assert.equal(updated.title, 'Updated GPU Diagram');
    assert.equal(updated.connections, 'Host -> Input Assembler -> 8x SM');

    await service1.saveWorkspace({
      selectedStimulusId: 'gpu_1',
      topKRatio: 0.45,
      temperature: 0.9,
      occludedPatchesByDiagram: {gpu_1: [14, 28]},
    });

    // Simulate full application restart with a fresh service instance pointing to the same directory
    const service2 = new DiagramStorageService(tmpDir);
    const loadedDiagrams = await service2.loadDiagrams();
    assert.equal(loadedDiagrams.recovered, false);
    assert.equal(loadedDiagrams.diagrams.length, 1);
    assert.equal(loadedDiagrams.diagrams[0].title, 'Updated GPU Diagram');
    assert.equal(loadedDiagrams.diagrams[0].connections, 'Host -> Input Assembler -> 8x SM');

    const loadedWs = await service2.loadWorkspace();
    assert.equal(loadedWs.recovered, false);
    assert.equal(loadedWs.config.selectedStimulusId, 'gpu_1');
    assert.equal(loadedWs.config.topKRatio, 0.45);
    assert.deepEqual(loadedWs.config.occludedPatchesByDiagram, {gpu_1: [14, 28]});

    // Delete persists across restart
    const del = await service2.deleteDiagram('gpu_1');
    assert.equal(del.deleted, true);

    const service3 = new DiagramStorageService(tmpDir);
    const afterDelete = await service3.loadDiagrams();
    assert.equal(afterDelete.diagrams.length, 0);
  } finally {
    await fs.rm(tmpDir, {recursive: true, force: true});
  }
});

test('DiagramStorageService recovers gracefully from corrupted JSON files', async () => {
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'eel-corrupt-test-'));
  try {
    await fs.writeFile(path.join(tmpDir, 'diagrams.json'), '{bad json!!!', 'utf-8');
    await fs.writeFile(path.join(tmpDir, 'workspace.json'), 'not-json', 'utf-8');

    const service = new DiagramStorageService(tmpDir);
    const diagramsRes = await service.loadDiagrams();
    assert.equal(diagramsRes.recovered, true);
    assert.deepEqual(diagramsRes.diagrams, []);

    const wsRes = await service.loadWorkspace();
    assert.equal(wsRes.recovered, true);
    assert.equal(wsRes.config.selectedStimulusId, 'circuit');
  } finally {
    await fs.rm(tmpDir, {recursive: true, force: true});
  }
});
