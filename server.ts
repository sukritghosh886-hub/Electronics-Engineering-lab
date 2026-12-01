import express from 'express';
import fs from 'fs';
import path from 'path';
import {fileURLToPath} from 'url';
import dotenv from 'dotenv';
import {DiagramStorageService} from './server/storage';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PORT = 3000;

async function startServer() {
  const app = express();
  const storage = new DiagramStorageService(path.resolve(__dirname, '.data'));
  app.use(express.json({limit: '12mb'}));

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      hasGeminiKey: Boolean(process.env.GEMINI_API_KEY),
    });
  });

  app.get('/api/diagrams', async (_req, res) => {
    try {
      const result = await storage.loadDiagrams();
      res.json(result);
    } catch {
      res.status(500).json({error: 'Failed to load persisted diagrams'});
    }
  });

  app.post('/api/diagrams', async (req, res) => {
    try {
      const diagram = await storage.createOrReplaceDiagram(req.body);
      res.status(201).json({diagram});
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Invalid diagram payload';
      res.status(400).json({error: msg});
    }
  });

  app.put('/api/diagrams/:id', async (req, res) => {
    try {
      const updated = await storage.updateDiagram(req.params.id, req.body);
      if (!updated) {
        res.status(404).json({error: 'Diagram not found'});
        return;
      }
      res.json({diagram: updated});
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Invalid diagram update';
      res.status(400).json({error: msg});
    }
  });

  app.delete('/api/diagrams/:id', async (req, res) => {
    try {
      const result = await storage.deleteDiagram(req.params.id);
      res.json(result);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Invalid diagram id';
      res.status(400).json({error: msg});
    }
  });

  app.get('/api/workspace', async (_req, res) => {
    try {
      const result = await storage.loadWorkspace();
      res.json(result);
    } catch {
      res.status(500).json({error: 'Failed to load workspace configuration'});
    }
  });

  app.put('/api/workspace', async (req, res) => {
    try {
      const config = await storage.saveWorkspace(req.body);
      res.json({config});
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Invalid workspace configuration';
      res.status(400).json({error: msg});
    }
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
      let absImagePath: string | null = null;
      let imageMimeType = 'image/jpeg';

      if (typeof imagePath === 'string') {
        if (imagePath.startsWith('/src/assets/images/')) {
          const baseDir = path.resolve(__dirname, 'src', 'assets', 'images');
          const resolved = path.resolve(__dirname, imagePath.slice(1));
          if (resolved.startsWith(baseDir + path.sep)) {
            absImagePath = resolved;
          }
        } else if (imagePath.startsWith('/assets/aistudio/')) {
          const baseDir = path.resolve(__dirname, 'public', 'assets', 'aistudio');
          const resolved = path.resolve(__dirname, 'public', imagePath.slice(1));
          if (resolved.startsWith(baseDir + path.sep)) {
            absImagePath = resolved;
            imageMimeType = resolved.endsWith('.png') ? 'image/png' : 'image/jpeg';
          }
        }
      }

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
        contents.unshift({inlineData: {mimeType: imageMimeType, data: b64}});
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
