import fs from 'fs/promises';
import path from 'path';
import {
  DEFAULT_WORKSPACE_CONFIG,
  SAFE_ID_REGEX,
  SavedDiagram,
  WorkspaceConfig,
  sanitizeDiagram,
  sanitizeWorkspaceConfig,
} from '../src/types/diagrams';

interface DiagramsEnvelope {
  version: number;
  diagrams: SavedDiagram[];
}

interface WorkspaceEnvelope {
  version: number;
  config: WorkspaceConfig;
}

export class DiagramStorageService {
  private readonly dataDir: string;
  private readonly diagramsPath: string;
  private readonly workspacePath: string;
  private writeQueue: Promise<unknown> = Promise.resolve();

  constructor(dataDir?: string) {
    this.dataDir = path.resolve(dataDir || path.resolve(process.cwd(), '.data'));
    this.diagramsPath = this.resolveConfinedPath('diagrams.json');
    this.workspacePath = this.resolveConfinedPath('workspace.json');
  }

  private resolveConfinedPath(filename: string): string {
    const resolved = path.resolve(this.dataDir, filename);
    if (!resolved.startsWith(this.dataDir + path.sep)) {
      throw new Error(`Invalid storage path outside data directory: ${filename}`);
    }
    return resolved;
  }

  private enqueue<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.writeQueue.then(fn, fn);
    this.writeQueue = next.then(
      () => undefined,
      () => undefined,
    );
    return next;
  }

  private async ensureDir(): Promise<void> {
    await fs.mkdir(this.dataDir, {recursive: true});
  }

  private async atomicWriteJson(targetPath: string, payload: unknown): Promise<void> {
    await this.ensureDir();
    const tmpPath = `${targetPath}.${process.pid}.${Date.now()}.tmp`;
    const serialized = JSON.stringify(payload, null, 2);
    await fs.writeFile(tmpPath, serialized, 'utf-8');
    await fs.rename(tmpPath, targetPath);
  }

  private async quarantineCorruptFile(targetPath: string): Promise<void> {
    try {
      const backupPath = `${targetPath}.corrupt-${Date.now()}`;
      await fs.rename(targetPath, backupPath);
    } catch {
      // ignore if already absent or unmovable
    }
  }

  async loadDiagrams(): Promise<{diagrams: SavedDiagram[]; recovered: boolean}> {
    try {
      const raw = await fs.readFile(this.diagramsPath, 'utf-8');
      const parsed = JSON.parse(raw) as Partial<DiagramsEnvelope> | unknown[];
      const rawList = Array.isArray(parsed)
        ? parsed
        : parsed && typeof parsed === 'object' && Array.isArray(parsed.diagrams)
          ? parsed.diagrams
          : null;

      if (!rawList) {
        await this.quarantineCorruptFile(this.diagramsPath);
        return {diagrams: [], recovered: true};
      }

      const clean: SavedDiagram[] = [];
      let hadInvalid = false;
      for (const item of rawList) {
        const sanitized = sanitizeDiagram(item);
        if (sanitized) {
          clean.push(sanitized);
        } else {
          hadInvalid = true;
        }
      }

      if (hadInvalid) {
        await this.enqueue(() =>
          this.atomicWriteJson(this.diagramsPath, {version: 1, diagrams: clean}),
        );
      }

      return {diagrams: clean, recovered: hadInvalid};
    } catch (err: unknown) {
      const code = (err as NodeJS.ErrnoException)?.code;
      if (code === 'ENOENT') {
        return {diagrams: [], recovered: false};
      }
      await this.quarantineCorruptFile(this.diagramsPath);
      return {diagrams: [], recovered: true};
    }
  }

  async createOrReplaceDiagram(input: unknown): Promise<SavedDiagram> {
    const candidate = sanitizeDiagram(input);
    if (!candidate) {
      throw new Error('Invalid diagram payload');
    }

    return this.enqueue(async () => {
      const {diagrams} = await this.loadDiagrams();
      const now = new Date().toISOString();
      const idx = diagrams.findIndex((d) => d.id === candidate.id);
      const record: SavedDiagram = {
        ...candidate,
        createdAt: idx >= 0 ? diagrams[idx].createdAt : candidate.createdAt || now,
        updatedAt: now,
      };
      const nextList =
        idx >= 0
          ? diagrams.map((d, i) => (i === idx ? record : d))
          : [record, ...diagrams];

      await this.atomicWriteJson(this.diagramsPath, {version: 1, diagrams: nextList});
      return record;
    });
  }

  async updateDiagram(id: string, patch: unknown): Promise<SavedDiagram | null> {
    if (!SAFE_ID_REGEX.test(id)) {
      throw new Error('Invalid diagram identifier');
    }
    if (!patch || typeof patch !== 'object') {
      throw new Error('Invalid update payload');
    }

    return this.enqueue(async () => {
      const {diagrams} = await this.loadDiagrams();
      const existingIdx = diagrams.findIndex((d) => d.id === id);
      const patchObj = patch as Record<string, unknown>;

      // Allow creating/updating a full record (e.g., first edit on a built-in diagram)
      const base = existingIdx >= 0 ? diagrams[existingIdx] : patchObj.baseDiagram;
      if (!base || typeof base !== 'object') {
        return null;
      }

      const merged = sanitizeDiagram({
        ...(base as Record<string, unknown>),
        ...patchObj,
        id,
        updatedAt: new Date().toISOString(),
      });
      if (!merged) {
        throw new Error('Updated diagram failed validation');
      }

      const nextList =
        existingIdx >= 0
          ? diagrams.map((d, i) => (i === existingIdx ? merged : d))
          : [merged, ...diagrams];

      await this.atomicWriteJson(this.diagramsPath, {version: 1, diagrams: nextList});
      return merged;
    });
  }

  async deleteDiagram(id: string): Promise<{deleted: boolean}> {
    if (!SAFE_ID_REGEX.test(id)) {
      throw new Error('Invalid diagram identifier');
    }

    return this.enqueue(async () => {
      const {diagrams} = await this.loadDiagrams();
      const filtered = diagrams.filter((d) => d.id !== id);
      const deleted = filtered.length !== diagrams.length;
      if (deleted) {
        await this.atomicWriteJson(this.diagramsPath, {version: 1, diagrams: filtered});
      }
      return {deleted};
    });
  }

  async loadWorkspace(): Promise<{config: WorkspaceConfig; recovered: boolean}> {
    try {
      const raw = await fs.readFile(this.workspacePath, 'utf-8');
      const parsed = JSON.parse(raw) as Partial<WorkspaceEnvelope>;
      if (!parsed || typeof parsed !== 'object' || !parsed.config) {
        await this.quarantineCorruptFile(this.workspacePath);
        return {config: {...DEFAULT_WORKSPACE_CONFIG}, recovered: true};
      }
      const config = sanitizeWorkspaceConfig(parsed.config);
      return {config, recovered: false};
    } catch (err: unknown) {
      const code = (err as NodeJS.ErrnoException)?.code;
      if (code === 'ENOENT') {
        return {config: {...DEFAULT_WORKSPACE_CONFIG}, recovered: false};
      }
      await this.quarantineCorruptFile(this.workspacePath);
      return {config: {...DEFAULT_WORKSPACE_CONFIG}, recovered: true};
    }
  }

  async saveWorkspace(input: unknown): Promise<WorkspaceConfig> {
    if (!input || typeof input !== 'object') {
      throw new Error('Invalid workspace configuration');
    }

    return this.enqueue(async () => {
      const {config: current} = await this.loadWorkspace();
      const merged = sanitizeWorkspaceConfig({
        ...current,
        ...(input as Record<string, unknown>),
        updatedAt: new Date().toISOString(),
      });
      await this.atomicWriteJson(this.workspacePath, {version: 1, config: merged});
      return merged;
    });
  }
}
