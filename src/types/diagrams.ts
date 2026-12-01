import type {ModalityMode, SalienceRule} from '../utils/salienceEngine';

export type OverlayMode = 'salience' | 'topk' | 'roi';

export interface DiagramReasoningStep {
  step: number;
  label: string;
  detail: string;
  anchorPatches: number[];
}

export interface VisualStimulus {
  id: string;
  title: string;
  dataset: string;
  subject: string;
  description?: string;
  connections?: string;
  imagePath: string;
  questionStandard: string;
  questionVisionOnly: string;
  options: string[];
  goldAnswer: string;
  reasoningSteps: DiagramReasoningStep[];
  attnScores: number[];
  perturbScores: number[];
  roiMask: number[];
}

export interface SavedDiagram extends VisualStimulus {
  isBuiltInOverride?: boolean;
  createdAt: string;
  updatedAt: string;
}

export interface WorkspaceConfig {
  selectedStimulusId: string;
  modalityMode: ModalityMode;
  rule: SalienceRule;
  topKRatio: number;
  temperature: number;
  overlayMode: OverlayMode;
  occludedPatchesByDiagram: Record<string, number[]>;
  activeStepByDiagram: Record<string, number | null>;
  updatedAt: string;
}

export const PATCH_COUNT = 144;
export const SAFE_ID_REGEX = /^[a-zA-Z0-9_-]{1,80}$/;

export const DEFAULT_WORKSPACE_CONFIG: WorkspaceConfig = {
  selectedStimulusId: 'circuit',
  modalityMode: 'vision_only',
  rule: 'hybrid',
  topKRatio: 0.35,
  temperature: 0.7,
  overlayMode: 'salience',
  occludedPatchesByDiagram: {},
  activeStepByDiagram: {},
  updatedAt: new Date(0).toISOString(),
};

export function isSafeImageSource(src: unknown): src is string {
  if (typeof src !== 'string') return false;
  const trimmed = src.trim();
  if (!trimmed || trimmed.length > 12 * 1024 * 1024) return false;
  if (trimmed.startsWith('/src/assets/') || trimmed.startsWith('/assets/')) {
    return !trimmed.includes('..');
  }
  return /^data:image\/(png|jpeg|jpg|webp|gif|svg\+xml);base64,[A-Za-z0-9+/=]+$/.test(
    trimmed,
  );
}

export function sanitizeNumberArray144(
  input: unknown,
  fallback = 0,
): number[] | null {
  if (!Array.isArray(input) || input.length !== PATCH_COUNT) {
    return null;
  }
  return input.map((val) => {
    const num = typeof val === 'number' && Number.isFinite(val) ? val : fallback;
    return Math.max(0, Math.min(1, Number(num.toFixed(4))));
  });
}

export function sanitizeBinaryMask144(input: unknown): number[] | null {
  if (!Array.isArray(input) || input.length !== PATCH_COUNT) {
    return null;
  }
  return input.map((val) => (Number(val) > 0.5 ? 1 : 0));
}

function clampString(val: unknown, fallback: string, maxLen: number): string {
  if (typeof val !== 'string') return fallback;
  return val.slice(0, maxLen);
}

export function sanitizeReasoningSteps(input: unknown): DiagramReasoningStep[] {
  if (!Array.isArray(input)) return [];
  const out: DiagramReasoningStep[] = [];
  for (let i = 0; i < Math.min(input.length, 12); i++) {
    const raw = input[i];
    if (!raw || typeof raw !== 'object') continue;
    const obj = raw as Record<string, unknown>;
    const stepNum =
      typeof obj.step === 'number' && Number.isInteger(obj.step) && obj.step > 0
        ? obj.step
        : i + 1;
    const label = clampString(obj.label, `Step ${stepNum}`, 160).trim() || `Step ${stepNum}`;
    const detail = clampString(obj.detail, '', 600);
    const anchors = Array.isArray(obj.anchorPatches)
      ? obj.anchorPatches
          .filter(
            (n): n is number =>
              typeof n === 'number' && Number.isInteger(n) && n >= 0 && n < PATCH_COUNT,
          )
          .slice(0, 32)
      : [];
    out.push({
      step: stepNum,
      label,
      detail,
      anchorPatches: anchors,
    });
  }
  return out;
}

export function sanitizeDiagram(input: unknown): SavedDiagram | null {
  if (!input || typeof input !== 'object') return null;
  const obj = input as Record<string, unknown>;

  if (typeof obj.id !== 'string' || !SAFE_ID_REGEX.test(obj.id)) {
    return null;
  }
  if (!isSafeImageSource(obj.imagePath)) {
    return null;
  }

  const attnScores = sanitizeNumberArray144(obj.attnScores);
  const perturbScores = sanitizeNumberArray144(obj.perturbScores);
  const roiMask = sanitizeBinaryMask144(obj.roiMask);
  if (!attnScores || !perturbScores || !roiMask) {
    return null;
  }

  const title = clampString(obj.title, 'Untitled Diagram', 140).trim();
  if (!title) return null;

  const now = new Date().toISOString();
  const options = Array.isArray(obj.options)
    ? obj.options
        .filter((o): o is string => typeof o === 'string')
        .map((o) => o.slice(0, 120))
        .slice(0, 16)
    : [];

  return {
    id: obj.id,
    title,
    dataset: clampString(obj.dataset, 'Saved Circuit / GPU Diagram', 120),
    subject: clampString(obj.subject, 'Uploaded Schematic', 120),
    description: clampString(obj.description, '', 1200),
    connections: clampString(obj.connections, '', 800),
    imagePath: obj.imagePath,
    questionStandard: clampString(
      obj.questionStandard,
      'Analyze the diagram, identify labeled components and connections, and compute the target quantity.',
      1200,
    ),
    questionVisionOnly: clampString(
      obj.questionVisionOnly,
      '[Vision-Only Protocol] Diagram evaluated directly from visual patches and component labels.',
      1200,
    ),
    options,
    goldAnswer: clampString(obj.goldAnswer, 'User Input (Open Evaluation)', 160),
    reasoningSteps: sanitizeReasoningSteps(obj.reasoningSteps),
    attnScores,
    perturbScores,
    roiMask,
    isBuiltInOverride: Boolean(obj.isBuiltInOverride),
    createdAt:
      typeof obj.createdAt === 'string' && !Number.isNaN(Date.parse(obj.createdAt))
        ? obj.createdAt
        : now,
    updatedAt:
      typeof obj.updatedAt === 'string' && !Number.isNaN(Date.parse(obj.updatedAt))
        ? obj.updatedAt
        : now,
  };
}

export function sanitizeWorkspaceConfig(input: unknown): WorkspaceConfig {
  if (!input || typeof input !== 'object') {
    return {...DEFAULT_WORKSPACE_CONFIG};
  }
  const obj = input as Record<string, unknown>;

  const selectedStimulusId =
    typeof obj.selectedStimulusId === 'string' && SAFE_ID_REGEX.test(obj.selectedStimulusId)
      ? obj.selectedStimulusId
      : DEFAULT_WORKSPACE_CONFIG.selectedStimulusId;

  const modalityMode: ModalityMode =
    obj.modalityMode === 'standard' || obj.modalityMode === 'vision_only'
      ? obj.modalityMode
      : DEFAULT_WORKSPACE_CONFIG.modalityMode;

  const rule: SalienceRule =
    obj.rule === 'uniform' ||
    obj.rule === 'attention' ||
    obj.rule === 'perturbation' ||
    obj.rule === 'hybrid'
      ? obj.rule
      : DEFAULT_WORKSPACE_CONFIG.rule;

  const topKRatio =
    typeof obj.topKRatio === 'number' && Number.isFinite(obj.topKRatio)
      ? Math.max(0.1, Math.min(1.0, Number(obj.topKRatio.toFixed(2))))
      : DEFAULT_WORKSPACE_CONFIG.topKRatio;

  const temperature =
    typeof obj.temperature === 'number' && Number.isFinite(obj.temperature)
      ? Math.max(0.2, Math.min(2.0, Number(obj.temperature.toFixed(2))))
      : DEFAULT_WORKSPACE_CONFIG.temperature;

  const overlayMode: OverlayMode =
    obj.overlayMode === 'salience' ||
    obj.overlayMode === 'topk' ||
    obj.overlayMode === 'roi'
      ? obj.overlayMode
      : DEFAULT_WORKSPACE_CONFIG.overlayMode;

  const occludedPatchesByDiagram: Record<string, number[]> = {};
  if (obj.occludedPatchesByDiagram && typeof obj.occludedPatchesByDiagram === 'object') {
    for (const [k, v] of Object.entries(obj.occludedPatchesByDiagram)) {
      if (!SAFE_ID_REGEX.test(k) || !Array.isArray(v)) continue;
      const valid = Array.from(
        new Set(
          v.filter(
            (idx): idx is number =>
              typeof idx === 'number' && Number.isInteger(idx) && idx >= 0 && idx < PATCH_COUNT,
          ),
        ),
      ).sort((a, b) => a - b);
      if (valid.length > 0) {
        occludedPatchesByDiagram[k] = valid;
      }
    }
  }

  const activeStepByDiagram: Record<string, number | null> = {};
  if (obj.activeStepByDiagram && typeof obj.activeStepByDiagram === 'object') {
    for (const [k, v] of Object.entries(obj.activeStepByDiagram)) {
      if (!SAFE_ID_REGEX.test(k)) continue;
      if (v === null) {
        activeStepByDiagram[k] = null;
      } else if (typeof v === 'number' && Number.isInteger(v) && v >= 1 && v <= 12) {
        activeStepByDiagram[k] = v;
      }
    }
  }

  return {
    selectedStimulusId,
    modalityMode,
    rule,
    topKRatio,
    temperature,
    overlayMode,
    occludedPatchesByDiagram,
    activeStepByDiagram,
    updatedAt:
      typeof obj.updatedAt === 'string' && !Number.isNaN(Date.parse(obj.updatedAt))
        ? obj.updatedAt
        : new Date().toISOString(),
  };
}
