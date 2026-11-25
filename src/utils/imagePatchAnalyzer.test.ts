import test from 'node:test';
import assert from 'node:assert/strict';
import {analyzePatchGridFromRgba} from './imagePatchAnalyzer';

function createSyntheticCircuitBuffer(width: number, height: number): Uint8ClampedArray {
  // Pure white background (255, 255, 255, 255)
  const buf = new Uint8ClampedArray(width * height * 4);
  buf.fill(255);

  const drawDarkPixel = (x: number, y: number) => {
    if (x < 0 || x >= width || y < 0 || y >= height) return;
    const idx = (y * width + x) * 4;
    buf[idx] = 15;
    buf[idx + 1] = 23;
    buf[idx + 2] = 42;
    buf[idx + 3] = 255;
  };

  // Draw dense circuit resistor + label glyph strokes inside patch row=4, col=6
  // Patch row 4 => y in [40, 50), col 6 => x in [60, 70) for 120x120 image
  for (let y = 41; y < 49; y++) {
    for (let x = 61; x < 69; x++) {
      if ((x + y) % 2 === 0) {
        drawDarkPixel(x, y);
      }
    }
  }

  // Draw a thin horizontal wire across row=8, cols 2..9
  for (let x = 22; x < 98; x++) {
    drawDarkPixel(x, 85);
  }

  return buf;
}

test('analyzePatchGridFromRgba assigns highest salience to dense component patches over blank background', () => {
  const width = 120;
  const height = 120;
  const buf = createSyntheticCircuitBuffer(width, height);
  const result = analyzePatchGridFromRgba(buf, width, height, 12, 12);

  assert.equal(result.attnScores.length, 144);
  assert.equal(result.perturbScores.length, 144);
  assert.equal(result.roiMask.length, 144);

  const densePatchIdx = 4 * 12 + 6; // row 4, col 6
  const emptyCornerIdx = 0; // row 0, col 0
  const wirePatchIdx = 8 * 12 + 4; // simple straight wire

  assert.ok(result.attnScores[densePatchIdx] > 0.8);
  assert.ok(result.perturbScores[densePatchIdx] > result.perturbScores[wirePatchIdx]);
  assert.equal(result.attnScores[emptyCornerIdx], 0);
  assert.equal(result.roiMask[densePatchIdx], 1);
  assert.equal(result.roiMask[emptyCornerIdx], 0);
  assert.ok(result.foregroundPatchCount >= 1);
});

test('analyzePatchGridFromRgba handles empty dimensions gracefully', () => {
  const result = analyzePatchGridFromRgba(new Uint8ClampedArray(0), 0, 0, 12, 12);
  assert.equal(result.attnScores.length, 144);
  assert.equal(result.foregroundPatchCount, 0);
});
