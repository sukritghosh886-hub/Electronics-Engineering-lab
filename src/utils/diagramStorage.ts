import {
  DEFAULT_WORKSPACE_CONFIG,
  SavedDiagram,
  VisualStimulus,
  WorkspaceConfig,
  sanitizeDiagram,
  sanitizeWorkspaceConfig,
} from '../types/diagrams';

const IDB_NAME = 'electronics_lab_storage';
const IDB_VERSION = 1;
const STORE_DIAGRAMS = 'diagrams';
const STORE_META = 'meta';
const LS_WORKSPACE_KEY = 'electronics_lab_workspace_v1';

export interface LoadedLabState {
  diagrams: SavedDiagram[];
  workspace: WorkspaceConfig;
  source: 'server' | 'local_cache' | 'default';
  warning: string | null;
}

/**
 * Pure merge helper: places user-created saved diagrams first, and overlays
 * any saved edits onto matching built-in benchmark stimuli.
 */
export function mergeBuiltInAndSavedDiagrams(
  builtIn: readonly VisualStimulus[],
  saved: readonly SavedDiagram[],
): VisualStimulus[] {
  const builtInMap = new Map(builtIn.map((item) => [item.id, item]));
  const savedById = new Map(saved.map((item) => [item.id, item]));

  const customDiagrams: VisualStimulus[] = [];
  for (const item of saved) {
    if (!builtInMap.has(item.id)) {
      customDiagrams.push(item);
    }
  }

  const mergedBuiltIn = builtIn.map((base) => {
    const override = savedById.get(base.id);
    if (!override) return base;
    return {
      ...base,
      ...override,
      // Always retain built-in goldAnswer/options unless explicitly overridden non-empty
      options: override.options.length > 0 ? override.options : base.options,
      goldAnswer: override.goldAnswer || base.goldAnswer,
      reasoningSteps:
        override.reasoningSteps.length > 0 ? override.reasoningSteps : base.reasoningSteps,
    };
  });

  return [...customDiagrams, ...mergedBuiltIn];
}

function openDatabase(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(IDB_NAME, IDB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_DIAGRAMS)) {
          db.createObjectStore(STORE_DIAGRAMS, {keyPath: 'id'});
        }
        if (!db.objectStoreNames.contains(STORE_META)) {
          db.createObjectStore(STORE_META, {keyPath: 'key'});
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function idbReadAllDiagrams(): Promise<{diagrams: SavedDiagram[]; corrupted: boolean}> {
  const db = await openDatabase();
  if (!db) return {diagrams: [], corrupted: false};
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_DIAGRAMS, 'readonly');
      const store = tx.objectStore(STORE_DIAGRAMS);
      const req = store.getAll();
      req.onsuccess = () => {
        const rawList = Array.isArray(req.result) ? req.result : [];
        const clean: SavedDiagram[] = [];
        let corrupted = false;
        for (const row of rawList) {
          const parsed = sanitizeDiagram(row);
          if (parsed) {
            clean.push(parsed);
          } else {
            corrupted = true;
          }
        }
        db.close();
        resolve({diagrams: clean, corrupted});
      };
      req.onerror = () => {
        db.close();
        resolve({diagrams: [], corrupted: false});
      };
    } catch {
      db.close();
      resolve({diagrams: [], corrupted: false});
    }
  });
}

async function idbReplaceAllDiagrams(diagrams: readonly SavedDiagram[]): Promise<void> {
  const db = await openDatabase();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(STORE_DIAGRAMS, 'readwrite');
      const store = tx.objectStore(STORE_DIAGRAMS);
      store.clear();
      for (const item of diagrams) {
        store.put(item);
      }
      tx.oncomplete = () => {
        db.close();
        resolve();
      };
      tx.onerror = () => {
        db.close();
        resolve();
      };
    } catch {
      db.close();
      resolve();
    }
  });
}

export function readLocalWorkspaceMirror(): {
  config: WorkspaceConfig | null;
  corrupted: boolean;
} {
  if (typeof localStorage === 'undefined') {
    return {config: null, corrupted: false};
  }
  try {
    const raw = localStorage.getItem(LS_WORKSPACE_KEY);
    if (!raw) return {config: null, corrupted: false};
    const parsed = JSON.parse(raw);
    return {config: sanitizeWorkspaceConfig(parsed), corrupted: false};
  } catch {
    try {
      localStorage.removeItem(LS_WORKSPACE_KEY);
    } catch {
      // ignore
    }
    return {config: {...DEFAULT_WORKSPACE_CONFIG}, corrupted: true};
  }
}

function writeLocalWorkspaceMirror(config: WorkspaceConfig): void {
  if (typeof localStorage === 'undefined') return;
  try {
    localStorage.setItem(LS_WORKSPACE_KEY, JSON.stringify(config));
  } catch {
    // ignore quota errors on mirror
  }
}

export async function loadInitialLabState(): Promise<LoadedLabState> {
  let warning: string | null = null;
  const idbResult = await idbReadAllDiagrams();
  const localMirror = readLocalWorkspaceMirror();

  if (idbResult.corrupted || localMirror.corrupted) {
    warning = 'Recovered from corrupted local cache entries.';
  }

  try {
    const [diagramsRes, workspaceRes] = await Promise.all([
      fetch('/api/diagrams'),
      fetch('/api/workspace'),
    ]);

    if (diagramsRes.ok && workspaceRes.ok) {
      const diagramsJson = (await diagramsRes.json()) as {
        diagrams?: unknown[];
        recovered?: boolean;
      };
      const workspaceJson = (await workspaceRes.json()) as {
        config?: unknown;
        recovered?: boolean;
      };

      const serverDiagrams: SavedDiagram[] = Array.isArray(diagramsJson.diagrams)
        ? diagramsJson.diagrams
            .map((item) => sanitizeDiagram(item))
            .filter((item): item is SavedDiagram => item !== null)
        : [];

      const serverWorkspace = sanitizeWorkspaceConfig(workspaceJson.config);

      if (diagramsJson.recovered || workspaceJson.recovered) {
        warning =
          'Detected corrupted persisted storage on server and restored valid records automatically.';
      }

      await idbReplaceAllDiagrams(serverDiagrams);
      writeLocalWorkspaceMirror(serverWorkspace);

      return {
        diagrams: serverDiagrams,
        workspace: serverWorkspace,
        source: 'server',
        warning,
      };
    }
  } catch {
    // Backend unavailable; fall back to IndexedDB + localStorage cache
  }

  if (idbResult.diagrams.length > 0 || localMirror.config) {
    return {
      diagrams: idbResult.diagrams,
      workspace: localMirror.config ?? {...DEFAULT_WORKSPACE_CONFIG},
      source: 'local_cache',
      warning:
        warning ??
        'Backend storage unreachable; loaded last cached diagrams from local browser storage.',
    };
  }

  return {
    diagrams: [],
    workspace: {...DEFAULT_WORKSPACE_CONFIG},
    source: 'default',
    warning,
  };
}

export async function persistCreateDiagram(
  diagram: SavedDiagram,
  allSavedAfter: readonly SavedDiagram[],
): Promise<{ok: boolean; diagram: SavedDiagram; error?: string}> {
  await idbReplaceAllDiagrams(allSavedAfter);
  try {
    const res = await fetch('/api/diagrams', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(diagram),
    });
    if (!res.ok) {
      const errData = (await res.json().catch(() => ({}))) as {error?: string};
      return {
        ok: false,
        diagram,
        error: errData.error || 'Failed to persist diagram to server storage.',
      };
    }
    const data = (await res.json()) as {diagram?: unknown};
    const sanitized = sanitizeDiagram(data.diagram) ?? diagram;
    return {ok: true, diagram: sanitized};
  } catch {
    return {
      ok: false,
      diagram,
      error: 'Saved locally; server sync will retry on next action.',
    };
  }
}

export async function persistUpdateDiagram(
  id: string,
  updatedDiagram: SavedDiagram,
  allSavedAfter: readonly SavedDiagram[],
): Promise<{ok: boolean; diagram: SavedDiagram; error?: string}> {
  await idbReplaceAllDiagrams(allSavedAfter);
  try {
    const res = await fetch(`/api/diagrams/${encodeURIComponent(id)}`, {
      method: 'PUT',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({...updatedDiagram, baseDiagram: updatedDiagram}),
    });
    if (!res.ok) {
      const errData = (await res.json().catch(() => ({}))) as {error?: string};
      return {
        ok: false,
        diagram: updatedDiagram,
        error: errData.error || 'Failed to save diagram changes to server.',
      };
    }
    const data = (await res.json()) as {diagram?: unknown};
    const sanitized = sanitizeDiagram(data.diagram) ?? updatedDiagram;
    return {ok: true, diagram: sanitized};
  } catch {
    return {
      ok: false,
      diagram: updatedDiagram,
      error: 'Saved changes locally; server unreachable.',
    };
  }
}

export async function persistDeleteDiagram(
  id: string,
  allSavedAfter: readonly SavedDiagram[],
): Promise<{ok: boolean; error?: string}> {
  await idbReplaceAllDiagrams(allSavedAfter);
  try {
    const res = await fetch(`/api/diagrams/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
    if (!res.ok) {
      return {ok: false, error: 'Failed to delete diagram from server storage.'};
    }
    return {ok: true};
  } catch {
    return {ok: false, error: 'Removed from local cache; server unreachable.'};
  }
}

export async function persistWorkspaceConfig(
  config: WorkspaceConfig,
): Promise<{ok: boolean}> {
  writeLocalWorkspaceMirror(config);
  try {
    const res = await fetch('/api/workspace', {
      method: 'PUT',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(config),
    });
    return {ok: res.ok};
  } catch {
    return {ok: false};
  }
}
