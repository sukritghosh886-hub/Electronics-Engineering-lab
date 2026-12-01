import {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import {VISUAL_STIMULI} from '../data/researchData';
import {
  DEFAULT_WORKSPACE_CONFIG,
  SavedDiagram,
  VisualStimulus,
  WorkspaceConfig,
} from '../types/diagrams';
import {
  loadInitialLabState,
  mergeBuiltInAndSavedDiagrams,
  persistCreateDiagram,
  persistDeleteDiagram,
  persistUpdateDiagram,
  persistWorkspaceConfig,
} from '../utils/diagramStorage';

const BUILT_IN_IDS = new Set(VISUAL_STIMULI.map((item) => item.id));

export interface PersistentLabState {
  allStimuli: VisualStimulus[];
  savedDiagrams: SavedDiagram[];
  builtInIds: ReadonlySet<string>;
  savedOverrideIds: ReadonlySet<string>;
  workspace: WorkspaceConfig;
  activeStimulus: VisualStimulus;
  isHydrated: boolean;
  isSyncing: boolean;
  storageError: string | null;
  dismissStorageError: () => void;
  selectStimulus: (id: string) => void;
  updateWorkspace: (patch: Partial<WorkspaceConfig>) => void;
  togglePatchOcclusion: (diagramId: string, patchIdx: number) => void;
  clearOcclusions: (diagramId: string) => void;
  setActiveStepForDiagram: (diagramId: string, step: number | null) => void;
  createDiagram: (stimulus: VisualStimulus) => Promise<void>;
  updateDiagramMetadata: (id: string, patch: Partial<VisualStimulus>) => void;
  deleteOrResetDiagram: (id: string) => Promise<void>;
}

export function usePersistentLabState(): PersistentLabState {
  const [savedDiagrams, setSavedDiagrams] = useState<SavedDiagram[]>([]);
  const [workspace, setWorkspace] = useState<WorkspaceConfig>(DEFAULT_WORKSPACE_CONFIG);
  const [isHydrated, setIsHydrated] = useState(false);
  const [isSyncing, setIsSyncing] = useState(false);
  const [storageError, setStorageError] = useState<string | null>(null);

  const savedRef = useRef<SavedDiagram[]>(savedDiagrams);
  savedRef.current = savedDiagrams;

  const workspaceRef = useRef<WorkspaceConfig>(workspace);
  workspaceRef.current = workspace;

  const workspaceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const diagramEditTimersRef = useRef<Map<string, ReturnType<typeof setTimeout>>>(new Map());

  // Load persisted diagrams and user workspace configuration on startup
  useEffect(() => {
    let active = true;
    void (async () => {
      const loaded = await loadInitialLabState();
      if (!active) return;
      setSavedDiagrams(loaded.diagrams);
      setWorkspace(loaded.workspace);
      if (loaded.warning) {
        setStorageError(loaded.warning);
      }
      setIsHydrated(true);
    })();
    return () => {
      active = false;
    };
  }, []);

  // Flush pending debounced workspace writes on page hide/unload
  useEffect(() => {
    const flushPending = () => {
      if (workspaceTimerRef.current) {
        clearTimeout(workspaceTimerRef.current);
        workspaceTimerRef.current = null;
        void persistWorkspaceConfig(workspaceRef.current);
      }
    };
    window.addEventListener('pagehide', flushPending);
    return () => {
      window.removeEventListener('pagehide', flushPending);
      flushPending();
      for (const timer of diagramEditTimersRef.current.values()) {
        clearTimeout(timer);
      }
      diagramEditTimersRef.current.clear();
    };
  }, []);

  const allStimuli = useMemo(
    () => mergeBuiltInAndSavedDiagrams(VISUAL_STIMULI, savedDiagrams),
    [savedDiagrams],
  );

  const savedOverrideIds = useMemo(
    () => new Set(savedDiagrams.map((d) => d.id)),
    [savedDiagrams],
  );

  const activeStimulus = useMemo(
    () =>
      allStimuli.find((item) => item.id === workspace.selectedStimulusId) ??
      allStimuli[0],
    [allStimuli, workspace.selectedStimulusId],
  );

  const scheduleWorkspacePersist = useCallback((nextConfig: WorkspaceConfig) => {
    if (workspaceTimerRef.current) {
      clearTimeout(workspaceTimerRef.current);
    }
    workspaceTimerRef.current = setTimeout(() => {
      workspaceTimerRef.current = null;
      void persistWorkspaceConfig(nextConfig);
    }, 220);
  }, []);

  const updateWorkspace = useCallback(
    (patch: Partial<WorkspaceConfig>) => {
      setWorkspace((prev) => {
        const next: WorkspaceConfig = {
          ...prev,
          ...patch,
          updatedAt: new Date().toISOString(),
        };
        workspaceRef.current = next;
        scheduleWorkspacePersist(next);
        return next;
      });
    },
    [scheduleWorkspacePersist],
  );

  const selectStimulus = useCallback(
    (id: string) => {
      updateWorkspace({selectedStimulusId: id});
    },
    [updateWorkspace],
  );

  const togglePatchOcclusion = useCallback(
    (diagramId: string, patchIdx: number) => {
      setWorkspace((prev) => {
        const current = new Set(prev.occludedPatchesByDiagram[diagramId] ?? []);
        if (current.has(patchIdx)) {
          current.delete(patchIdx);
        } else {
          current.add(patchIdx);
        }
        const nextList = Array.from(current).sort((a, b) => a - b);
        const nextMap = {...prev.occludedPatchesByDiagram};
        if (nextList.length > 0) {
          nextMap[diagramId] = nextList;
        } else {
          delete nextMap[diagramId];
        }
        const next: WorkspaceConfig = {
          ...prev,
          occludedPatchesByDiagram: nextMap,
          updatedAt: new Date().toISOString(),
        };
        workspaceRef.current = next;
        scheduleWorkspacePersist(next);
        return next;
      });
    },
    [scheduleWorkspacePersist],
  );

  const clearOcclusions = useCallback(
    (diagramId: string) => {
      setWorkspace((prev) => {
        const nextOccluded = {...prev.occludedPatchesByDiagram};
        delete nextOccluded[diagramId];
        const nextSteps = {...prev.activeStepByDiagram};
        delete nextSteps[diagramId];
        const next: WorkspaceConfig = {
          ...prev,
          occludedPatchesByDiagram: nextOccluded,
          activeStepByDiagram: nextSteps,
          updatedAt: new Date().toISOString(),
        };
        workspaceRef.current = next;
        scheduleWorkspacePersist(next);
        return next;
      });
    },
    [scheduleWorkspacePersist],
  );

  const setActiveStepForDiagram = useCallback(
    (diagramId: string, step: number | null) => {
      setWorkspace((prev) => {
        const nextSteps = {...prev.activeStepByDiagram};
        if (step === null) {
          delete nextSteps[diagramId];
        } else {
          nextSteps[diagramId] = step;
        }
        const next: WorkspaceConfig = {
          ...prev,
          activeStepByDiagram: nextSteps,
          updatedAt: new Date().toISOString(),
        };
        workspaceRef.current = next;
        scheduleWorkspacePersist(next);
        return next;
      });
    },
    [scheduleWorkspacePersist],
  );

  const createDiagram = useCallback(
    async (stimulus: VisualStimulus) => {
      const now = new Date().toISOString();
      const record: SavedDiagram = {
        ...stimulus,
        isBuiltInOverride: BUILT_IN_IDS.has(stimulus.id),
        createdAt: now,
        updatedAt: now,
      };
      const nextSaved = [record, ...savedRef.current.filter((d) => d.id !== record.id)];
      savedRef.current = nextSaved;
      setSavedDiagrams(nextSaved);

      // Select the newly created diagram immediately & persist workspace
      const nextWorkspace: WorkspaceConfig = {
        ...workspaceRef.current,
        selectedStimulusId: record.id,
        updatedAt: now,
      };
      workspaceRef.current = nextWorkspace;
      setWorkspace(nextWorkspace);

      setIsSyncing(true);
      const [createRes] = await Promise.all([
        persistCreateDiagram(record, nextSaved),
        persistWorkspaceConfig(nextWorkspace),
      ]);
      setIsSyncing(false);

      if (!createRes.ok && createRes.error) {
        setStorageError(createRes.error);
      } else {
        setStorageError(null);
      }
    },
    [],
  );

  const updateDiagramMetadata = useCallback(
    (id: string, patch: Partial<VisualStimulus>) => {
      const now = new Date().toISOString();
      const base =
        savedRef.current.find((d) => d.id === id) ??
        VISUAL_STIMULI.find((d) => d.id === id);
      if (!base) return;

      const updated: SavedDiagram = {
        ...base,
        ...patch,
        id,
        isBuiltInOverride: BUILT_IN_IDS.has(id),
        createdAt: 'createdAt' in base && typeof base.createdAt === 'string' ? base.createdAt : now,
        updatedAt: now,
      };

      const existsInSaved = savedRef.current.some((d) => d.id === id);
      const nextSaved = existsInSaved
        ? savedRef.current.map((d) => (d.id === id ? updated : d))
        : [updated, ...savedRef.current];

      savedRef.current = nextSaved;
      setSavedDiagrams(nextSaved);

      const existingTimer = diagramEditTimersRef.current.get(id);
      if (existingTimer) {
        clearTimeout(existingTimer);
      }
      const timer = setTimeout(() => {
        diagramEditTimersRef.current.delete(id);
        setIsSyncing(true);
        void persistUpdateDiagram(id, updated, savedRef.current).then((res) => {
          setIsSyncing(false);
          if (!res.ok && res.error) {
            setStorageError(res.error);
          }
        });
      }, 280);
      diagramEditTimersRef.current.set(id, timer);
    },
    [],
  );

  const deleteOrResetDiagram = useCallback(async (id: string) => {
    const pendingTimer = diagramEditTimersRef.current.get(id);
    if (pendingTimer) {
      clearTimeout(pendingTimer);
      diagramEditTimersRef.current.delete(id);
    }

    const nextSaved = savedRef.current.filter((d) => d.id !== id);
    savedRef.current = nextSaved;
    setSavedDiagrams(nextSaved);

    const isBuiltIn = BUILT_IN_IDS.has(id);
    const nextFallbackList = mergeBuiltInAndSavedDiagrams(VISUAL_STIMULI, nextSaved);
    const nextSelectedId =
      workspaceRef.current.selectedStimulusId === id && !isBuiltIn
        ? nextFallbackList[0]?.id ?? 'circuit'
        : workspaceRef.current.selectedStimulusId;

    const nextOccluded = {...workspaceRef.current.occludedPatchesByDiagram};
    const nextSteps = {...workspaceRef.current.activeStepByDiagram};
    delete nextOccluded[id];
    delete nextSteps[id];

    const nextWorkspace: WorkspaceConfig = {
      ...workspaceRef.current,
      selectedStimulusId: nextSelectedId,
      occludedPatchesByDiagram: nextOccluded,
      activeStepByDiagram: nextSteps,
      updatedAt: new Date().toISOString(),
    };
    workspaceRef.current = nextWorkspace;
    setWorkspace(nextWorkspace);

    setIsSyncing(true);
    const [delRes] = await Promise.all([
      persistDeleteDiagram(id, nextSaved),
      persistWorkspaceConfig(nextWorkspace),
    ]);
    setIsSyncing(false);

    if (!delRes.ok && delRes.error) {
      setStorageError(delRes.error);
    }
  }, []);

  return {
    allStimuli,
    savedDiagrams,
    builtInIds: BUILT_IN_IDS,
    savedOverrideIds,
    workspace,
    activeStimulus,
    isHydrated,
    isSyncing,
    storageError,
    dismissStorageError: () => setStorageError(null),
    selectStimulus,
    updateWorkspace,
    togglePatchOcclusion,
    clearOcclusions,
    setActiveStepForDiagram,
    createDiagram,
    updateDiagramMetadata,
    deleteOrResetDiagram,
  };
}
