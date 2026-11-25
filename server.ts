import express from 'express';
import fs from 'fs';
import path from 'path';
import {fileURLToPath} from 'url';
import dotenv from 'dotenv';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PORT = 3000;

async function startServer() {
  const app = express();
  app.use(express.json({limit: '10mb'}));

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      hasGeminiKey: Boolean(process.env.GEMINI_API_KEY),
    });
  });

  app.post('/api/probe', async (req, res) => {
    const {
      stimulusTitle,
      question,
      imagePath,
      imageDataUrl,
      occludedCount,
      modalityMode,
      topKRatio,
    } = req.body ?? {};
    const apiKey = process.env.GEMINI_API_KEY;
    if (!apiKey) {
      res.json({
        mode: 'deterministic',
        summary:
          'Live VLM probe unavailable in current environment; displaying deterministic salience and perturbation diagnostics.',
      });
      return;
    }

    try {
      const {GoogleGenAI} = await import('@google/genai');
      const ai = new GoogleGenAI({apiKey});
      const absImagePath =
        typeof imagePath === 'string' && imagePath.startsWith('/src/assets/images/')
          ? path.resolve(__dirname, imagePath.slice(1))
          : null;

      const contents: Array<string | {inlineData: {mimeType: string; data: string}}> = [
        `You are acting as the Teacher VLM evaluator in a Salient-Token Knowledge Distillation experiment (${modalityMode === 'vision_only' ? 'MMMU-Pro Vision-Only setting' : 'Standard Multimodal setting'}).`,
        `Stimulus: ${String(stimulusTitle || 'Visual Reasoning Diagram')}. Question: ${String(question || '')}.`,
        `Currently ${Number(occludedCount || 0)} of 144 spatial visual patches are occluded, with Top-K retention set to ${Math.round(Number(topKRatio || 0.35) * 100)}%.`,
        'Provide a concise 3-sentence scientific analysis: (1) the exact visual elements required to solve the problem, (2) the derived numerical answer, and (3) how occluding salient labels affects credit assignment.',
      ];

      if (typeof imageDataUrl === 'string' && imageDataUrl.startsWith('data:image/')) {
        const match = imageDataUrl.match(/^data:(image\/[a-zA-Z0-9.+-]+);base64,(.+)$/);
        if (match) {
          contents.unshift({inlineData: {mimeType: match[1], data: match[2]}});
        }
      } else if (absImagePath && fs.existsSync(absImagePath)) {
        const b64 = fs.readFileSync(absImagePath).toString('base64');
        contents.unshift({inlineData: {mimeType: 'image/jpeg', data: b64}});
      }

      const response = await ai.models.generateContent({
        model: 'gemini-2.5-flash',
        contents,
      });

      res.json({
        mode: 'live_vlm',
        summary: response.text || 'Probe completed with empty response.',
      });
    } catch {
      res.status(200).json({
        mode: 'deterministic',
        summary:
          'Live VLM probe unavailable in current environment; falling back to deterministic salience scoring.',
      });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const {createServer: createViteServer} = await import('vite');
    const vite = await createViteServer({
      server: {middlewareMode: true},
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Electronics Engineering Lab server listening on http://localhost:${PORT}`);
  });
}

startServer();
