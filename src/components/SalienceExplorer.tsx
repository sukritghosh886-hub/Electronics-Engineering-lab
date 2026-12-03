import React, {useMemo, useRef, useState} from 'react';
import {
  Check,
  Eye,
  Layers,
  Pencil,
  RotateCcw,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type {PersistentLabState} from '../hooks/usePersistentLabState';
import type {VisualStimulus} from '../types/diagrams';
import {analyzeCircuitImageDataUrl} from '../utils/imagePatchAnalyzer';
import {
  buildTopKWeights,
  combineSalienceScores,
  computeCreditAssignmentMetrics,
  SalienceRule,
} from '../utils/salienceEngine';

const MAX_UPLOAD_BYTES = 8 * 1024 * 1024;

interface SalienceExplorerProps {
  labState: PersistentLabState;
}

export const SalienceExplorer: React.FC<SalienceExplorerProps> = ({labState}) => {
  const {
    allStimuli,
    builtInIds,
    savedOverrideIds,
    workspace,
    activeStimulus: stimulus,
    isSyncing,
    storageError,
    dismissStorageError,
    selectStimulus,
    updateWorkspace,
    togglePatchOcclusion,
    clearOcclusions,
    setActiveStepForDiagram,
    createDiagram,
    updateDiagramMetadata,
    deleteOrResetDiagram,
  } = labState;

  const {modalityMode, rule, topKRatio, temperature, overlayMode} = workspace;
  const occludedPatches = useMemo(
    () => new Set(workspace.occludedPatchesByDiagram[stimulus.id] ?? []),
    [workspace.occludedPatchesByDiagram, stimulus.id],
  );
  const activeStep = workspace.activeStepByDiagram[stimulus.id] ?? null;

  const [hoveredPatch, setHoveredPatch] = useState<number | null>(null);
  const [imageError, setImageError] = useState<boolean>(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [isAnalyzingUpload, setIsAnalyzingUpload] = useState<boolean>(false);
  const [isEditingMetadata, setIsEditingMetadata] = useState<boolean>(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [probeState, setProbeState] = useState<{
    loading: boolean;
    mode: string | null;
    summary: string | null;
  }>({loading: false, mode: null, summary: null});

  const isCustomDiagram = !builtInIds.has(stimulus.id);
  const hasSavedOverride = builtInIds.has(stimulus.id) && savedOverrideIds.has(stimulus.id);

  const combinedScores = useMemo(
    () =>
      combineSalienceScores(
        stimulus.attnScores,
        stimulus.perturbScores,
        rule,
        occludedPatches,
      ),
    [stimulus.attnScores, stimulus.perturbScores, rule, occludedPatches],
  );

  const weights = useMemo(
    () => buildTopKWeights(combinedScores, topKRatio, temperature, rule),
    [combinedScores, topKRatio, temperature, rule],
  );

  const metrics = useMemo(
    () =>
      computeCreditAssignmentMetrics(
        weights,
        stimulus.roiMask,
        rule,
        modalityMode,
        occludedPatches,
        stimulus.perturbScores,
      ),
    [weights, stimulus.roiMask, rule, modalityMode, occludedPatches, stimulus.perturbScores],
  );

  const uniformBaselineMetrics = useMemo(() => {
    const uniW = buildTopKWeights(combinedScores, 1.0, 1.0, 'uniform');
    return computeCreditAssignmentMetrics(
      uniW,
      stimulus.roiMask,
      'uniform',
      modalityMode,
      occludedPatches,
      stimulus.perturbScores,
    );
  }, [combinedScores, stimulus.roiMask, modalityMode, occludedPatches, stimulus.perturbScores]);

  const highlightedAnchors = useMemo(() => {
    if (activeStep === null) return new Set<number>();
    const stepObj = stimulus.reasoningSteps.find((s) => s.step === activeStep);
    return new Set(stepObj?.anchorPatches ?? []);
  }, [activeStep, stimulus.reasoningSteps]);

  const handleSelectStimulus = (id: string) => {
    selectStimulus(id);
    setImageError(false);
    setUploadError(null);
    setIsEditingMetadata(false);
    setProbeState({loading: false, mode: null, summary: null});
  };

  const processCircuitFile = async (file: File) => {
    setUploadError(null);
    if (!file.type.startsWith('image/')) {
      setUploadError('Please upload a PNG, JPEG, WEBP, or SVG diagram image.');
      return;
    }
    if (file.size > MAX_UPLOAD_BYTES) {
      setUploadError('Image exceeds the 8 MB upload limit.');
      return;
    }

    setIsAnalyzingUpload(true);
    try {
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => {
          if (typeof reader.result === 'string') {
            resolve(reader.result);
          } else {
            reject(new Error('Invalid file data'));
          }
        };
        reader.onerror = () => reject(new Error('Failed to read image file'));
        reader.readAsDataURL(file);
      });

      const analyzed = await analyzeCircuitImageDataUrl(dataUrl);
      const topIndices = analyzed.attnScores
        .map((score, idx) => ({
          idx,
          score: 0.5 * score + 0.5 * (analyzed.perturbScores[idx] ?? 0),
        }))
        .sort((a, b) => b.score - a.score)
        .slice(0, 6)
        .map((item) => item.idx);

      const cleanTitle =
        file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim() ||
        'Uploaded Engineering Diagram';
      const newId = `diagram_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;

      const uploaded: VisualStimulus = {
        id: newId,
        title: cleanTitle,
        dataset: 'Saved User Diagram',
        subject: 'Custom Circuit / GPU Schematic',
        description: `Uploaded diagram (${analyzed.foregroundPatchCount} active visual patches extracted across 12×12 spatial grid).`,
        connections: '',
        imagePath: dataUrl,
        questionStandard:
          'Analyze the diagram, identify labeled components and connections, and compute the target electrical or architectural quantity.',
        questionVisionOnly:
          '[Vision-Only Protocol] Uploaded diagram evaluated directly from visual patch strokes and labels.',
        options: [],
        goldAnswer: 'User Input (Open Evaluation)',
        reasoningSteps: [
          {
            step: 1,
            label: 'Detect High-Contrast Junctions & Labels',
            detail: `Identified ${analyzed.foregroundPatchCount} active ink patches across the 12×12 spatial grid.`,
            anchorPatches: topIndices.slice(0, 2),
          },
          {
            step: 2,
            label: 'Filter Top-K Salient Components',
            detail:
              'Concentrates KL & projector alignment onto dense component labels while pruning empty margins.',
            anchorPatches: topIndices.slice(2, 4),
          },
          {
            step: 3,
            label: 'Verify Occlusion Sensitivity',
            detail:
              'Click highlighted patches to test perturbation drop and modality-shortcut risk.',
            anchorPatches: topIndices.slice(4, 6),
          },
        ],
        attnScores: analyzed.attnScores,
        perturbScores: analyzed.perturbScores,
        roiMask: analyzed.roiMask,
      };

      await createDiagram(uploaded);
      setImageError(false);
      setIsEditingMetadata(false);
      setProbeState({loading: false, mode: null, summary: null});
    } catch {
      setUploadError('Unable to decode the selected image file.');
    } finally {
      setIsAnalyzingUpload(false);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      void processCircuitFile(file);
    }
    e.target.value = '';
  };

  const handleRunProbe = async () => {
    setProbeState({loading: true, mode: null, summary: null});
    const effectiveQuestion =
      modalityMode === 'vision_only'
        ? stimulus.questionVisionOnly
        : stimulus.questionStandard;
    const isDataUrl = stimulus.imagePath.startsWith('data:image/');

    try {
      const res = await fetch('/api/probe', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          stimulusTitle: stimulus.title,
          question: effectiveQuestion,
          imagePath: isDataUrl ? undefined : stimulus.imagePath,
          imageDataUrl: isDataUrl ? stimulus.imagePath : undefined,
          occludedCount: occludedPatches.size,
          modalityMode,
          topKRatio,
        }),
      });
      const data = await res.json();
      setProbeState({
        loading: false,
        mode: data.mode ?? 'deterministic',
        summary: data.summary ?? 'Probe completed.',
      });
    } catch {
      setProbeState({
        loading: false,
        mode: 'deterministic',
        summary: `Deterministic fallback: ${metrics.activePatchCount}/144 patches retained; ROI attention mass ${(metrics.roiAttentionMass * 100).toFixed(1)}%.`,
      });
    }
  };

  const hoveredInfo = useMemo(() => {
    if (hoveredPatch === null) return null;
    const r = Math.floor(hoveredPatch / 12);
    const c = hoveredPatch % 12;
    return {
      idx: hoveredPatch,
      row: r,
      col: c,
      attn: stimulus.attnScores[hoveredPatch] ?? 0,
      perturb: stimulus.perturbScores[hoveredPatch] ?? 0,
      weight: weights[hoveredPatch] ?? 0,
      isRoi: stimulus.roiMask[hoveredPatch] === 1,
      isOccluded: occludedPatches.has(hoveredPatch),
    };
  }, [hoveredPatch, stimulus, weights, occludedPatches]);

  const maxWeight = useMemo(() => Math.max(...weights, 0.01), [weights]);

  return (
    <section className="mx-auto max-w-[1440px] px-6 py-8 space-y-6">
      {/* Section Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-slate-200 pb-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2 text-xs font-mono text-slate-500">
            <span>Asymmetric Split Console</span>
            <span aria-hidden="true">·</span>
            <span>12×12 Visual Token Grid (144 Patches)</span>
            {isSyncing && (
              <>
                <span aria-hidden="true">·</span>
                <span className="text-blue-700">Saving changes...</span>
              </>
            )}
          </div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Visual-Token Salience & Occlusion Explorer
          </h1>
        </div>
        <p className="text-xs text-slate-600 max-w-md">
          Click any grid patch over the diagram to simulate spatial mean-fill occlusion and inspect
          real-time shifts in credit assignment and modality-shortcut risk.
        </p>
      </div>

      {storageError && (
        <div
          role="alert"
          className="flex items-center justify-between gap-4 rounded-md border border-amber-300 bg-amber-50 px-4 py-2.5 text-xs text-amber-900"
        >
          <span>{storageError}</span>
          <button
            type="button"
            onClick={dismissStorageError}
            aria-label="Dismiss storage notice"
            className="text-amber-700 hover:text-amber-950 p-1"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      )}

      {/* Asymmetric Split Console: 340px Parameter Rail + Flex-1 Stage */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Control & Parameter Column */}
        <aside className="lg:col-span-4 xl:col-span-3 border border-slate-200 bg-white rounded-lg p-5 space-y-5">
          {/* Upload Custom Circuit / GPU Diagram */}
          <div className="space-y-2">
            <label
              htmlFor="circuit-upload-input"
              className="block text-xs font-semibold text-slate-700"
            >
              Upload Circuit / GPU Diagram
            </label>
            <input
              ref={fileInputRef}
              id="circuit-upload-input"
              type="file"
              accept="image/png,image/jpeg,image/webp,image/svg+xml"
              onChange={handleFileChange}
              className="sr-only"
            />
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                const file = e.dataTransfer.files?.[0];
                if (file) void processCircuitFile(file);
              }}
              className={`rounded-md border border-dashed p-3 text-center transition-colors ${
                isDragging
                  ? 'border-blue-600 bg-blue-50/70'
                  : 'border-slate-300 bg-slate-50/70'
              }`}
            >
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={isAnalyzingUpload}
                className="inline-flex w-full items-center justify-center gap-2 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 transition-colors hover:bg-slate-50 disabled:opacity-60"
              >
                <Upload className="h-3.5 w-3.5 text-blue-600" aria-hidden="true" />
                <span>
                  {isAnalyzingUpload ? 'Extracting Patches...' : 'Add Diagram Image'}
                </span>
              </button>
              <p className="mt-1.5 text-[11px] text-slate-500">
                PNG, JPG, WEBP, or SVG · Auto-saved
              </p>
            </div>
            {uploadError && (
              <p role="alert" className="text-xs text-rose-700 font-medium">
                {uploadError}
              </p>
            )}
          </div>

          {/* Stimulus Selection */}
          <div className="space-y-2 border-t border-slate-100 pt-4">
            <div className="flex items-center justify-between">
              <span className="block text-xs font-semibold text-slate-700">
                Benchmark Stimulus
              </span>
              <span className="text-[11px] font-mono tabular-nums text-slate-500">
                {allStimuli.length} saved
              </span>
            </div>
            <div className="grid grid-cols-1 gap-1.5 max-h-[340px] overflow-y-auto pr-0.5">
              {allStimuli.map((item) => {
                const active = item.id === stimulus.id;
                const isCustom = !builtInIds.has(item.id);
                return (
                  <div key={item.id} className="flex items-stretch gap-1">
                    <button
                      type="button"
                      onClick={() => handleSelectStimulus(item.id)}
                      className={`min-w-0 flex-1 text-left px-3 py-2 rounded-md border text-xs transition-colors duration-150 ${
                        active
                          ? 'border-blue-600 bg-blue-50/70 text-blue-900 font-medium'
                          : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      <div className="truncate">{item.title}</div>
                      <div className="text-[11px] text-slate-500 font-mono truncate">
                        {item.dataset}
                      </div>
                    </button>
                    {isCustom && (
                      <button
                        type="button"
                        onClick={() => void deleteOrResetDiagram(item.id)}
                        aria-label={`Delete diagram ${item.title}`}
                        className="px-2.5 rounded-md border border-slate-200 bg-white text-slate-500 hover:text-rose-700 hover:border-rose-200 transition-colors"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          {/* Modality Protocol */}
          <div className="space-y-2 border-t border-slate-100 pt-4">
            <span className="block text-xs font-semibold text-slate-700">
              Evaluation Modality
            </span>
            <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md">
              <button
                type="button"
                onClick={() => updateWorkspace({modalityMode: 'standard'})}
                className={`px-2.5 py-1.5 text-xs font-medium rounded whitespace-nowrap transition-colors ${
                  modalityMode === 'standard'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Standard
              </button>
              <button
                type="button"
                onClick={() => updateWorkspace({modalityMode: 'vision_only'})}
                className={`px-2.5 py-1.5 text-xs font-medium rounded whitespace-nowrap transition-colors ${
                  modalityMode === 'vision_only'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Vision-Only
              </button>
            </div>
          </div>

          {/* Salience Scoring Rule */}
          <div className="space-y-2 border-t border-slate-100 pt-4">
            <label
              htmlFor="salience-rule-select"
              className="block text-xs font-semibold text-slate-700"
            >
              Salience Scoring Rule
            </label>
            <select
              id="salience-rule-select"
              value={rule}
              onChange={(e) =>
                updateWorkspace({rule: e.target.value as SalienceRule})
              }
              className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
            >
              <option value="hybrid">Hybrid (0.5 Attn + 0.5 Perturb)</option>
              <option value="perturbation">Perturbation / Occlusion Drop</option>
              <option value="attention">Cross-Modal Attention Mass</option>
              <option value="uniform">Uniform KD Baseline (100%)</option>
            </select>
          </div>

          {/* Top-K & Temperature Sliders */}
          <div className="space-y-4 border-t border-slate-100 pt-4">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="topk-slider" className="font-semibold text-slate-700">
                  Top-K Visual Token Ratio
                </label>
                <span className="font-mono tabular-nums text-blue-700 font-medium">
                  {rule === 'uniform' ? '100%' : `${Math.round(topKRatio * 100)}%`}
                </span>
              </div>
              <input
                id="topk-slider"
                type="range"
                min={0.1}
                max={1.0}
                step={0.05}
                value={rule === 'uniform' ? 1.0 : topKRatio}
                disabled={rule === 'uniform'}
                onChange={(e) => updateWorkspace({topKRatio: Number(e.target.value)})}
                className="w-full accent-blue-600 disabled:opacity-40"
              />
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="temp-slider" className="font-semibold text-slate-700">
                  Weighting Temperature (τ)
                </label>
                <span className="font-mono tabular-nums text-blue-700 font-medium">
                  {rule === 'uniform' ? '1.00' : temperature.toFixed(2)}
                </span>
              </div>
              <input
                id="temp-slider"
                type="range"
                min={0.2}
                max={2.0}
                step={0.1}
                value={rule === 'uniform' ? 1.0 : temperature}
                disabled={rule === 'uniform'}
                onChange={(e) => updateWorkspace({temperature: Number(e.target.value)})}
                className="w-full accent-blue-600 disabled:opacity-40"
              />
            </div>
          </div>

          {/* Overlay Mode */}
          <div className="space-y-2 border-t border-slate-100 pt-4">
            <span className="block text-xs font-semibold text-slate-700">Canvas Overlay</span>
            <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-md">
              {(
                [
                  {id: 'salience', label: 'Heatmap'},
                  {id: 'topk', label: 'Top-K'},
                  {id: 'roi', label: 'ROI'},
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => updateWorkspace({overlayMode: opt.id})}
                  className={`px-2 py-1 text-[11px] font-medium rounded whitespace-nowrap transition-colors ${
                    overlayMode === opt.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {/* Actions */}
          <div className="flex flex-col gap-2 border-t border-slate-100 pt-4">
            <button
              type="button"
              onClick={handleRunProbe}
              disabled={probeState.loading}
              className="inline-flex items-center justify-center gap-2 rounded-md bg-blue-600 px-3 py-2 text-xs font-medium text-white transition-colors hover:bg-blue-700 disabled:opacity-60"
            >
              <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{probeState.loading ? 'Running Probe...' : 'Run Teacher Probe'}</span>
            </button>
            <button
              type="button"
              onClick={() => clearOcclusions(stimulus.id)}
              disabled={occludedPatches.size === 0 && activeStep === null}
              className="inline-flex items-center justify-center gap-2 rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 disabled:opacity-40"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Clear Occlusions ({occludedPatches.size})</span>
            </button>
          </div>
        </aside>

        {/* Main Viewport Stage + Credit Assignment Telemetry */}
        <div className="lg:col-span-8 xl:col-span-9 space-y-6">
          <div className="border border-slate-200 bg-white rounded-lg p-5 space-y-4">
            {/* Stimulus Prompt Strip + Edit Diagram Metadata Toggle */}
            <div className="flex flex-col gap-2.5 border-b border-slate-100 pb-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-mono text-slate-500">
                  {stimulus.dataset} · {stimulus.subject} ·{' '}
                  {isCustomDiagram ? (
                    <span className="text-blue-700 font-semibold">
                      Persisted Custom Diagram
                    </span>
                  ) : (
                    <>
                      Gold Answer:{' '}
                      <span className="text-slate-900 font-semibold">
                        {stimulus.goldAnswer}
                      </span>
                    </>
                  )}
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  {hasSavedOverride && (
                    <button
                      type="button"
                      onClick={() => void deleteOrResetDiagram(stimulus.id)}
                      className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-600 hover:text-slate-900 hover:bg-slate-50 whitespace-nowrap"
                    >
                      <RotateCcw className="h-3 w-3" aria-hidden="true" />
                      <span>Reset Default</span>
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setIsEditingMetadata((prev) => !prev)}
                    className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors ${
                      isEditingMetadata
                        ? 'border-blue-600 bg-blue-50 text-blue-700'
                        : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    {isEditingMetadata ? (
                      <>
                        <Check className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>Done Editing</span>
                      </>
                    ) : (
                      <>
                        <Pencil className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>Edit Metadata</span>
                      </>
                    )}
                  </button>
                </div>
              </div>

              {isEditingMetadata ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3 rounded-md border border-slate-200 bg-slate-50/70 p-4">
                  <div className="space-y-1">
                    <label
                      htmlFor="diagram-title-input"
                      className="block text-[11px] font-semibold text-slate-700"
                    >
                      Diagram Title
                    </label>
                    <input
                      id="diagram-title-input"
                      type="text"
                      value={stimulus.title}
                      onChange={(e) =>
                        updateDiagramMetadata(stimulus.id, {title: e.target.value})
                      }
                      className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
                    />
                  </div>

                  <div className="space-y-1">
                    <label
                      htmlFor="diagram-subject-input"
                      className="block text-[11px] font-semibold text-slate-700"
                    >
                      Subject / Category
                    </label>
                    <input
                      id="diagram-subject-input"
                      type="text"
                      value={stimulus.subject}
                      onChange={(e) =>
                        updateDiagramMetadata(stimulus.id, {subject: e.target.value})
                      }
                      className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
                    />
                  </div>

                  <div className="md:col-span-2 space-y-1">
                    <label
                      htmlFor="diagram-connections-input"
                      className="block text-[11px] font-semibold text-slate-700"
                    >
                      Connections & Signal Topology
                    </label>
                    <input
                      id="diagram-connections-input"
                      type="text"
                      value={stimulus.connections ?? ''}
                      onChange={(e) =>
                        updateDiagramMetadata(stimulus.id, {connections: e.target.value})
                      }
                      placeholder="e.g., Host → Input Assembler → 8× SM (SP/TF/L1) ↔ 6× (L2/FB)"
                      className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-mono text-slate-900 focus:border-blue-600 focus:outline-none"
                    />
                  </div>

                  <div className="md:col-span-2 space-y-1">
                    <label
                      htmlFor="diagram-description-input"
                      className="block text-[11px] font-semibold text-slate-700"
                    >
                      Description & Architectural Notes
                    </label>
                    <textarea
                      id="diagram-description-input"
                      rows={2}
                      value={stimulus.description ?? ''}
                      onChange={(e) =>
                        updateDiagramMetadata(stimulus.id, {description: e.target.value})
                      }
                      placeholder="Describe key blocks, component values, or architecture behavior..."
                      className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
                    />
                  </div>

                  <div className="md:col-span-2 space-y-1">
                    <label
                      htmlFor="diagram-prompt-input"
                      className="block text-[11px] font-semibold text-slate-700"
                    >
                      {modalityMode === 'vision_only'
                        ? 'Vision-Only Prompt'
                        : 'Standard Reasoning Prompt'}
                    </label>
                    <textarea
                      id="diagram-prompt-input"
                      rows={2}
                      value={
                        modalityMode === 'vision_only'
                          ? stimulus.questionVisionOnly
                          : stimulus.questionStandard
                      }
                      onChange={(e) =>
                        updateDiagramMetadata(
                          stimulus.id,
                          modalityMode === 'vision_only'
                            ? {questionVisionOnly: e.target.value}
                            : {questionStandard: e.target.value},
                        )
                      }
                      className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
                    />
                  </div>
                </div>
              ) : (
                <div className="space-y-1.5">
                  <p className="text-sm text-slate-800">
                    {modalityMode === 'vision_only'
                      ? stimulus.questionVisionOnly
                      : stimulus.questionStandard}
                  </p>
                  {(stimulus.description || stimulus.connections) && (
                    <div className="text-xs text-slate-600 space-y-0.5">
                      {stimulus.description && <p>{stimulus.description}</p>}
                      {stimulus.connections && (
                        <p className="font-mono text-[11px] text-slate-500">
                          Connections: {stimulus.connections}
                        </p>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Interactive Canvas + Side Telemetry */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
              {/* 4:3 Interactive Diagram with 12x12 Patch Grid */}
              <div className="xl:col-span-8 space-y-2">
                <div
                  data-testid="salience-patch-stage"
                  className="relative aspect-[4/3] w-full overflow-hidden rounded-md border border-slate-200 bg-white select-none"
                >
                  {!imageError ? (
                    <img
                      src={stimulus.imagePath}
                      alt={`${stimulus.title} visual reasoning diagram`}
                      referrerPolicy="no-referrer"
                      onError={() => setImageError(true)}
                      className="h-full w-full object-contain bg-white"
                    />
                  ) : (
                    <div className="flex h-full w-full flex-col items-center justify-center bg-slate-50 text-slate-500 p-6 text-center">
                      <Layers className="h-8 w-8 mb-2 text-slate-400" aria-hidden="true" />
                      <p className="text-sm font-medium text-slate-700">{stimulus.title}</p>
                      <p className="text-xs text-slate-500">{stimulus.dataset}</p>
                    </div>
                  )}

                  {/* 12x12 Interactive Spatial Patch Grid */}
                  <div
                    className="absolute inset-0 grid grid-cols-12 grid-rows-12 cursor-crosshair"
                    role="grid"
                    aria-label="12 by 12 visual token patch salience grid"
                  >
                    {Array.from({length: 144}).map((_, idx) => {
                      const r = Math.floor(idx / 12);
                      const c = idx % 12;
                      const w = weights[idx] ?? 0;
                      const score = combinedScores[idx] ?? 0;
                      const isRoi = stimulus.roiMask[idx] === 1;
                      const isOccluded = occludedPatches.has(idx);
                      const isAnchored = highlightedAnchors.has(idx);
                      const isKept = w > 1e-6;

                      let bgStyle: React.CSSProperties = {};
                      if (isOccluded) {
                        bgStyle = {
                          backgroundColor: 'rgba(15, 23, 42, 0.72)',
                        };
                      } else if (overlayMode === 'salience') {
                        const alpha =
                          rule === 'uniform'
                            ? 0.14
                            : Math.min(0.68, (w / maxWeight) * 0.65);
                        bgStyle = {
                          backgroundColor:
                            rule === 'uniform'
                              ? `rgba(100, 116, 139, ${alpha})`
                              : score > 0.65
                                ? `rgba(217, 119, 6, ${alpha})`
                                : `rgba(37, 99, 235, ${alpha})`,
                        };
                      } else if (overlayMode === 'topk') {
                        bgStyle = {
                          backgroundColor: isKept
                            ? 'rgba(37, 99, 235, 0.34)'
                            : 'rgba(248, 250, 252, 0.78)',
                        };
                      } else if (overlayMode === 'roi') {
                        bgStyle = {
                          backgroundColor: isRoi
                            ? 'rgba(5, 150, 105, 0.32)'
                            : 'rgba(15, 23, 42, 0.04)',
                        };
                      }

                      return (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => togglePatchOcclusion(stimulus.id, idx)}
                          onMouseEnter={() => setHoveredPatch(idx)}
                          onMouseLeave={() => setHoveredPatch(null)}
                          aria-label={`Patch row ${r} col ${c}, weight ${(w * 100).toFixed(2)} percent${
                            isOccluded ? ', occluded' : ''
                          }`}
                          style={bgStyle}
                          className={`border border-slate-900/10 transition-opacity duration-100 focus-visible:outline-2 focus-visible:outline-blue-600 ${
                            isAnchored ? 'ring-2 ring-inset ring-amber-500' : ''
                          }`}
                        />
                      );
                    })}
                  </div>
                </div>

                {/* Coordinate Telemetry Strip below diagram (unobstructed canvas) */}
                <div className="flex items-center justify-between gap-2 rounded-md bg-slate-900 px-3 py-1.5 text-[11px] font-mono tabular-nums text-white">
                  {hoveredInfo ? (
                    <>
                      <span>
                        Patch ({hoveredInfo.row}, {hoveredInfo.col}) · Attn{' '}
                        {hoveredInfo.attn.toFixed(2)} · Perturb{' '}
                        {hoveredInfo.perturb.toFixed(2)}
                      </span>
                      <span>
                        KD Weight {(hoveredInfo.weight * 100).toFixed(2)}% ·{' '}
                        {hoveredInfo.isOccluded
                          ? 'OCCLUDED'
                          : hoveredInfo.isRoi
                            ? 'CAUSAL ROI'
                            : 'BACKGROUND'}
                      </span>
                    </>
                  ) : (
                    <>
                      <span>Hover patch to inspect Attn / Perturb / KD Weight</span>
                      <span>Click patch to occlude · {occludedPatches.size} masked</span>
                    </>
                  )}
                </div>

                {/* Color Legend */}
                <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-slate-600 font-mono">
                  <div className="flex items-center gap-3">
                    <span className="inline-flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-xs bg-amber-600/80 inline-block" />
                      High Causal Salience
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-xs bg-blue-600/60 inline-block" />
                      Secondary Retained
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-xs bg-slate-900/80 inline-block" />
                      Occluded Patch
                    </span>
                  </div>
                  <span className="tabular-nums">
                    Active: {metrics.activePatchCount}/144 ({metrics.activeTokenPct}%)
                  </span>
                </div>
              </div>

              {/* Right: Live Credit-Assignment & Diagnostic Readouts */}
              <div className="xl:col-span-4 space-y-4">
                <div className="border border-slate-200 rounded-md p-4 bg-slate-50/60 space-y-3">
                  <div className="flex items-center justify-between">
                    <h2 className="text-xs font-semibold text-slate-900">
                      Credit Assignment Telemetry
                    </h2>
                    <span className="text-[11px] font-mono text-slate-500">
                      {modalityMode === 'vision_only' ? 'Vision-Only' : 'Standard'}
                    </span>
                  </div>

                  <dl className="space-y-2.5 text-xs">
                    <div className="flex items-center justify-between">
                      <dt className="text-slate-600">ROI Attention Mass</dt>
                      <dd className="font-mono tabular-nums font-semibold text-slate-900">
                        {(metrics.roiAttentionMass * 100).toFixed(1)}%
                        <span className="ml-1.5 text-[11px] font-normal text-slate-500">
                          (uni {(uniformBaselineMetrics.roiAttentionMass * 100).toFixed(1)}%)
                        </span>
                      </dd>
                    </div>

                    <div className="flex items-center justify-between">
                      <dt className="text-slate-600">Background Leakage</dt>
                      <dd className="font-mono tabular-nums font-semibold text-slate-900">
                        {(metrics.backgroundLeakage * 100).toFixed(1)}%
                      </dd>
                    </div>

                    <div className="flex items-center justify-between">
                      <dt className="text-slate-600">ROI Precision@R</dt>
                      <dd className="font-mono tabular-nums font-semibold text-blue-700">
                        {metrics.roiPrecisionAtR.toFixed(2)}
                      </dd>
                    </div>

                    <div className="flex items-center justify-between">
                      <dt className="text-slate-600">Visual FLOPs Pruned</dt>
                      <dd className="font-mono tabular-nums font-semibold text-emerald-700">
                        {metrics.computeSavingsPct.toFixed(1)}%
                      </dd>
                    </div>

                    <div className="flex items-center justify-between">
                      <dt className="text-slate-600">Shortcut Prior Risk</dt>
                      <dd
                        className={`font-mono tabular-nums font-semibold ${
                          metrics.modalityShortcutRisk > 0.55
                            ? 'text-rose-700'
                            : metrics.modalityShortcutRisk > 0.3
                              ? 'text-amber-700'
                              : 'text-emerald-700'
                        }`}
                      >
                        {metrics.modalityShortcutRisk > 0.55
                          ? '▲ High'
                          : metrics.modalityShortcutRisk > 0.3
                            ? '● Moderate'
                            : '● Low'}{' '}
                        ({(metrics.modalityShortcutRisk * 100).toFixed(0)}%)
                      </dd>
                    </div>

                    {occludedPatches.size > 0 && (
                      <div className="flex items-center justify-between border-t border-slate-200 pt-2">
                        <dt className="text-slate-700 font-medium">Predicted Acc. Drop</dt>
                        <dd className="font-mono tabular-nums font-semibold text-rose-700">
                          -{metrics.predictedConfidenceDropPct.toFixed(1)}%
                        </dd>
                      </div>
                    )}
                  </dl>
                </div>

                {/* Teacher Probe Output */}
                {probeState.summary && (
                  <div className="border border-blue-200 bg-blue-50/50 rounded-md p-3.5 space-y-1.5">
                    <div className="flex items-center justify-between text-[11px] font-mono text-blue-800">
                      <span>
                        {probeState.mode === 'live_vlm'
                          ? 'Live VLM Teacher Probe'
                          : 'Deterministic Salience Probe'}
                      </span>
                      <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                    </div>
                    <p className="text-xs leading-relaxed text-slate-700">
                      {probeState.summary}
                    </p>
                  </div>
                )}

                {/* Grounded Reasoning Trace */}
                <div className="border border-slate-200 rounded-md p-4 space-y-2.5">
                  <h3 className="text-xs font-semibold text-slate-900">
                    Grounded Reasoning Steps (Click to Highlight Patches)
                  </h3>
                  <div className="space-y-2">
                    {stimulus.reasoningSteps.map((st, stepIdx) => {
                      const selected = activeStep === st.step;
                      if (isEditingMetadata) {
                        return (
                          <div
                            key={st.step}
                            className="rounded border border-slate-200 bg-slate-50/60 p-2.5 space-y-1.5"
                          >
                            <input
                              type="text"
                              aria-label={`Step ${st.step} label`}
                              value={st.label}
                              onChange={(e) => {
                                const nextSteps = stimulus.reasoningSteps.map((row, idx) =>
                                  idx === stepIdx ? {...row, label: e.target.value} : row,
                                );
                                updateDiagramMetadata(stimulus.id, {
                                  reasoningSteps: nextSteps,
                                });
                              }}
                              className="w-full rounded border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-900 focus:border-blue-600 focus:outline-none"
                            />
                            <textarea
                              rows={2}
                              aria-label={`Step ${st.step} detail`}
                              value={st.detail}
                              onChange={(e) => {
                                const nextSteps = stimulus.reasoningSteps.map((row, idx) =>
                                  idx === stepIdx ? {...row, detail: e.target.value} : row,
                                );
                                updateDiagramMetadata(stimulus.id, {
                                  reasoningSteps: nextSteps,
                                });
                              }}
                              className="w-full rounded border border-slate-300 bg-white px-2 py-1 text-xs text-slate-700 focus:border-blue-600 focus:outline-none"
                            />
                          </div>
                        );
                      }

                      return (
                        <button
                          key={st.step}
                          type="button"
                          onClick={() =>
                            setActiveStepForDiagram(
                              stimulus.id,
                              selected ? null : st.step,
                            )
                          }
                          className={`w-full text-left rounded border p-2.5 transition-colors ${
                            selected
                              ? 'border-amber-500 bg-amber-50/70'
                              : 'border-slate-200 bg-white hover:bg-slate-50'
                          }`}
                        >
                          <div className="flex items-start justify-between gap-2 text-xs font-medium text-slate-900">
                            <span>
                              Step {st.step}: {st.label}
                            </span>
                            <span className="font-mono text-[11px] text-slate-500 whitespace-nowrap shrink-0">
                              {st.anchorPatches.length} ROI
                            </span>
                          </div>
                          <p className="mt-1 text-xs text-slate-600 leading-snug">
                            {st.detail}
                          </p>
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
