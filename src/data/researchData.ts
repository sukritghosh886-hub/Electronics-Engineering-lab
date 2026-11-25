export interface VisualStimulus {
  id: string;
  title: string;
  dataset: string;
  subject: string;
  imagePath: string;
  questionStandard: string;
  questionVisionOnly: string;
  options: string[];
  goldAnswer: string;
  reasoningSteps: Array<{
    step: number;
    label: string;
    detail: string;
    anchorPatches: number[];
  }>;
  attnScores: number[];
  perturbScores: number[];
  roiMask: number[];
}

export interface BenchmarkResultRow {
  id: string;
  model: string;
  role: 'Teacher' | 'Baseline' | 'Proposed';
  mmmuProStandard: number;
  mmmuProVisionOnly: number;
  ai2d: number;
  chartQaPro: number;
  activeVisualTokens: number;
  activeTokenPct: number;
  stepTflops: number;
  evalTokensPerSample: number;
}

export interface AblationRulePoint {
  rule: string;
  visionOnlyAcc: number;
  standardAcc: number;
  roiPrecision: number;
  bgLeakage: number;
}

export interface AblationTopKPoint {
  topK: number;
  tau03: number;
  tau07: number;
  tau12: number;
  computePct: number;
}

export interface AblationBudgetPoint {
  steps: number;
  uniformVisionOnly: number;
  salientVisionOnly: number;
  uniformStd: number;
  salientStd: number;
}

export type FailureCategory =
  | 'Visual Perception / OCR Miss'
  | 'Reasoning Step Error'
  | 'Modality Shortcut / Prior'
  | 'Option Parsing Error';

export interface FailureCase {
  id: string;
  sampleId: string;
  dataset: string;
  split: 'Standard' | 'Vision-Only';
  model: 'Base Student' | 'Uniform KD' | 'Salient-Token KD';
  category: FailureCategory;
  subject: string;
  goldOption: string;
  predictedOption: string;
  visualRoiRecall: number;
  textPriorConfidence: number;
  promptExcerpt: string;
  diagnosis: string;
}

export interface FailureSummaryRow {
  model: 'Base Student' | 'Uniform KD' | 'Salient-Token KD';
  totalErrors: number;
  ocrMissPct: number;
  reasoningErrorPct: number;
  modalityShortcutPct: number;
  optionParsePct: number;
}

function buildSpatialGrid(
  peaks: Array<{r: number; c: number; sigma: number; weight: number}>,
  noiseBase = 0.04,
): {scores: number[]; roi: number[]} {
  const scores: number[] = [];
  const roi: number[] = [];
  for (let r = 0; r < 12; r++) {
    for (let c = 0; c < 12; c++) {
      let val = noiseBase + ((r * 7 + c * 13) % 5) * 0.012;
      let isRoi = false;
      for (const p of peaks) {
        const d2 = (r - p.r) ** 2 + (c - p.c) ** 2;
        val += p.weight * Math.exp(-d2 / (2 * p.sigma * p.sigma));
        if (d2 <= 2.2) isRoi = true;
      }
      scores.push(Number(Math.min(1, val).toFixed(3)));
      roi.push(isRoi ? 1 : 0);
    }
  }
  return {scores, roi};
}

const circuitAttn = buildSpatialGrid([
  {r: 3, c: 5, sigma: 1.15, weight: 0.88}, // R1 = 1kΩ
  {r: 8, c: 4, sigma: 1.15, weight: 0.86}, // R2 = 1kΩ
  {r: 3, c: 7, sigma: 1.25, weight: 0.94}, // R3 = 10kΩ
  {r: 5, c: 6, sigma: 1.1, weight: 0.72},  // G galvanometer
  {r: 8, c: 8, sigma: 1.2, weight: 0.82},  // Rx unknown
]);
const circuitPerturb = buildSpatialGrid([
  {r: 3, c: 5, sigma: 1.0, weight: 0.92},
  {r: 8, c: 4, sigma: 1.0, weight: 0.90},
  {r: 3, c: 7, sigma: 1.1, weight: 0.97},
  {r: 5, c: 6, sigma: 0.9, weight: 0.65},
  {r: 8, c: 8, sigma: 1.0, weight: 0.78},
], 0.02);

const pulleyAttn = buildSpatialGrid([
  {r: 8, c: 3, sigma: 1.2, weight: 0.91},  // 30° angle
  {r: 4, c: 4, sigma: 1.25, weight: 0.85}, // m1 block
  {r: 2, c: 9, sigma: 1.1, weight: 0.62},  // pulley
  {r: 6, c: 9, sigma: 1.2, weight: 0.88},  // m2 block
  {r: 3, c: 6, sigma: 1.0, weight: 0.68},  // T tension
]);
const pulleyPerturb = buildSpatialGrid([
  {r: 8, c: 3, sigma: 1.05, weight: 0.96},
  {r: 4, c: 4, sigma: 1.1, weight: 0.82},
  {r: 6, c: 9, sigma: 1.05, weight: 0.89},
  {r: 3, c: 6, sigma: 0.95, weight: 0.58},
], 0.02);

const enthalpyAttn = buildSpatialGrid([
  {r: 4, c: 2, sigma: 1.15, weight: 0.78}, // Ea(uncat) 180
  {r: 5, c: 6, sigma: 1.25, weight: 0.95}, // Ea(cat) 90 kJ/mol
  {r: 7, c: 7, sigma: 1.2, weight: 0.93},  // ΔH -40 kJ/mol
  {r: 7, c: 2, sigma: 1.0, weight: 0.62},  // Reactants 100
  {r: 8, c: 10, sigma: 1.0, weight: 0.65}, // Products 60
]);
const enthalpyPerturb = buildSpatialGrid([
  {r: 5, c: 6, sigma: 1.05, weight: 0.98},
  {r: 7, c: 7, sigma: 1.05, weight: 0.96},
  {r: 4, c: 2, sigma: 0.95, weight: 0.52},
  {r: 8, c: 10, sigma: 0.95, weight: 0.55},
], 0.02);

const spectralAttn = buildSpatialGrid([
  {r: 2, c: 7, sigma: 1.2, weight: 0.95},  // Peak 1.05 at 370-420
  {r: 3, c: 5, sigma: 1.15, weight: 0.89}, // Peak 0.85 at 310-360
  {r: 10, c: 5, sigma: 1.1, weight: 0.72}, // 310-360 x-axis label
  {r: 10, c: 7, sigma: 1.1, weight: 0.75}, // 370-420 x-axis label
  {r: 2, c: 2, sigma: 1.1, weight: 0.58},  // Legend
]);
const spectralPerturb = buildSpatialGrid([
  {r: 2, c: 7, sigma: 1.05, weight: 0.97},
  {r: 3, c: 5, sigma: 1.05, weight: 0.92},
  {r: 10, c: 5, sigma: 0.95, weight: 0.68},
  {r: 10, c: 7, sigma: 0.95, weight: 0.71},
], 0.02);

export const VISUAL_STIMULI: VisualStimulus[] = [
  {
    id: 'circuit',
    title: 'Wheatstone Bridge Equilibrium',
    dataset: 'MMMU-Pro · Electrical Eng.',
    subject: 'Circuit Analysis',
    imagePath: '/src/assets/images/stim_circuit_diagram_1795460377623.jpg',
    questionStandard:
      'For the Wheatstone bridge circuit shown to reach null galvanometer deflection (Ig = 0), given the labeled branch values in the diagram, what must be the unknown resistance Rx?',
    questionVisionOnly:
      '[Vision-Only Protocol] Question and options A–J are embedded inside the rendered figure. Read R1, R2, R3, and G directly from visual patches.',
    options: ['1.0 kΩ', '2.5 kΩ', '5.0 kΩ', '8.0 kΩ', '10.0 kΩ', '12.0 kΩ', '15.0 kΩ', '20.0 kΩ', '24.0 kΩ', '100.0 kΩ'],
    goldAnswer: 'E (10.0 kΩ)',
    reasoningSteps: [
      {
        step: 1,
        label: 'Locate Left Ratio Arm',
        detail: 'Read R1 = 1 kΩ (upper-left) and R2 = 1 kΩ (lower-left) across node A.',
        anchorPatches: [41, 100],
      },
      {
        step: 2,
        label: 'Inspect Variable Branch & Null Detector',
        detail: 'Verify galvanometer G null condition (Ig = 0) and read R3 = 10 kΩ.',
        anchorPatches: [43, 66],
      },
      {
        step: 3,
        label: 'Compute Balanced Bridge Ratio',
        detail: 'Rx = (R2 / R1) × R3 = (1 kΩ / 1 kΩ) × 10 kΩ = 10.0 kΩ (Option E).',
        anchorPatches: [104],
      },
    ],
    attnScores: circuitAttn.scores,
    perturbScores: circuitPerturb.scores,
    roiMask: circuitPerturb.roi,
  },
  {
    id: 'pulley',
    title: 'Inclined Plane Pulley Statics',
    dataset: 'MMMU-Pro · Physics',
    subject: 'Classical Mechanics',
    imagePath: '/src/assets/images/stim_pulley_mechanics_1795460377253.jpg',
    questionStandard:
      'Assuming the inclined plane and pulley shown are frictionless and the system is in static equilibrium, if m1 = 8.0 kg, what hanging mass m2 balances the incline component of W1?',
    questionVisionOnly:
      '[Vision-Only Protocol] Extract the incline angle θ = 30° and force geometry directly from visual patches without text hints.',
    options: ['2.0 kg', '3.2 kg', '4.0 kg', '4.6 kg', '5.5 kg', '6.9 kg', '8.0 kg', '9.8 kg', '12.0 kg', '16.0 kg'],
    goldAnswer: 'C (4.0 kg)',
    reasoningSteps: [
      {
        step: 1,
        label: 'Read Incline Angle Geometry',
        detail: 'Extract angle θ = 30° from the bottom-left wedge arc.',
        anchorPatches: [99],
      },
      {
        step: 2,
        label: 'Resolve Force Balance Along Ramp',
        detail: 'T = W1 sin(30°) = m1 g × 0.5 along the incline vector.',
        anchorPatches: [52, 42],
      },
      {
        step: 3,
        label: 'Equate Hanging Mass Tension',
        detail: 'm2 g = T ⇒ m2 = 8.0 × sin(30°) = 4.0 kg (Option C).',
        anchorPatches: [81],
      },
    ],
    attnScores: pulleyAttn.scores,
    perturbScores: pulleyPerturb.scores,
    roiMask: pulleyPerturb.roi,
  },
  {
    id: 'enthalpy',
    title: 'Catalyzed Reaction Energy Profile',
    dataset: 'MMMU-Pro · Chemistry',
    subject: 'Chemical Kinetics',
    imagePath: '/src/assets/images/stim_enthalpy_chart_1795460377734.jpg',
    questionStandard:
      'Using the reaction coordinate diagram, what is the reverse activation energy Ea(rev, cat) for converting Products (C + D) back to Reactants (A + B) via the catalyzed pathway?',
    questionVisionOnly:
      '[Vision-Only Protocol] Read Ea(cat) = 90 kJ/mol and ΔH = -40 kJ/mol directly from curve annotations.',
    options: ['40 kJ/mol', '50 kJ/mol', '60 kJ/mol', '90 kJ/mol', '100 kJ/mol', '130 kJ/mol', '140 kJ/mol', '180 kJ/mol', '220 kJ/mol', '240 kJ/mol'],
    goldAnswer: 'F (130 kJ/mol)',
    reasoningSteps: [
      {
        step: 1,
        label: 'Identify Catalyzed Barrier',
        detail: 'Locate solid TS_cat curve labeled Ea(cat) = 90 kJ/mol.',
        anchorPatches: [66],
      },
      {
        step: 2,
        label: 'Extract Reaction Enthalpy ΔH',
        detail: 'Read exothermic drop ΔH = -40 kJ/mol between Reactants (100) and Products (60).',
        anchorPatches: [91, 106],
      },
      {
        step: 3,
        label: 'Compute Reverse Barrier',
        detail: 'Ea(rev, cat) = Ea(cat) + |ΔH| = 90 + 40 = 130 kJ/mol (Option F).',
        anchorPatches: [66, 91],
      },
    ],
    attnScores: enthalpyAttn.scores,
    perturbScores: enthalpyPerturb.scores,
    roiMask: enthalpyPerturb.roi,
  },
  {
    id: 'spectral',
    title: 'Wavelength Band Spectral Absorbance',
    dataset: 'ChartQA-Pro · Analytical Chem.',
    subject: 'Chart Reasoning',
    imagePath: '/src/assets/images/stim_spectral_chart_1795460378769.jpg',
    questionStandard:
      'What is the difference in peak spectral absorbance between the highest bar in the 370–420 nm band and the highest bar in the 310–360 nm band?',
    questionVisionOnly:
      '[Vision-Only Protocol] Localize bar value labels 1.05 and 0.85 within dense multi-series trendline clutter.',
    options: ['0.12 a.u.', '0.15 a.u.', '0.20 a.u.', '0.24 a.u.', '0.27 a.u.', '0.33 a.u.', '0.40 a.u.', '0.53 a.u.', '0.85 a.u.', '1.05 a.u.'],
    goldAnswer: 'C (0.20 a.u.)',
    reasoningSteps: [
      {
        step: 1,
        label: 'Locate 370–420 nm Peak Bar',
        detail: 'Read highest cobalt bar label = 1.05 a.u. above 370–420 nm band.',
        anchorPatches: [31, 127],
      },
      {
        step: 2,
        label: 'Locate 310–360 nm Peak Bar',
        detail: 'Read highest cobalt bar label = 0.85 a.u. above 310–360 nm band.',
        anchorPatches: [41, 125],
      },
      {
        step: 3,
        label: 'Subtract Peak Absorbances',
        detail: '1.05 − 0.85 = 0.20 a.u. (Option C).',
        anchorPatches: [31, 41],
      },
    ],
    attnScores: spectralAttn.scores,
    perturbScores: spectralPerturb.scores,
    roiMask: spectralPerturb.roi,
  },
];

export const BENCHMARK_RESULTS: BenchmarkResultRow[] = [
  {
    id: 'teacher',
    model: 'Qwen2.5-VL-7B-Instruct',
    role: 'Teacher',
    mmmuProStandard: 46.8,
    mmmuProVisionOnly: 39.4,
    ai2d: 81.2,
    chartQaPro: 78.6,
    activeVisualTokens: 576,
    activeTokenPct: 100,
    stepTflops: 28.4,
    evalTokensPerSample: 742,
  },
  {
    id: 'zero_shot',
    model: 'Zero-Shot Student (3B)',
    role: 'Baseline',
    mmmuProStandard: 31.2,
    mmmuProVisionOnly: 21.8,
    ai2d: 69.4,
    chartQaPro: 64.1,
    activeVisualTokens: 576,
    activeTokenPct: 100,
    stepTflops: 0.0,
    evalTokensPerSample: 690,
  },
  {
    id: 'uniform_kd',
    model: 'Uniform KD Student (3B)',
    role: 'Baseline',
    mmmuProStandard: 35.9,
    mmmuProVisionOnly: 25.1,
    ai2d: 73.6,
    chartQaPro: 69.8,
    activeVisualTokens: 576,
    activeTokenPct: 100,
    stepTflops: 11.8,
    evalTokensPerSample: 704,
  },
  {
    id: 'salient_kd',
    model: 'Salient-Token KD Student (3B)',
    role: 'Proposed',
    mmmuProStandard: 39.4,
    mmmuProVisionOnly: 30.6,
    ai2d: 77.1,
    chartQaPro: 74.5,
    activeVisualTokens: 202,
    activeTokenPct: 35,
    stepTflops: 7.4,
    evalTokensPerSample: 483,
  },
];

export const ABLATION_A_RULES: AblationRulePoint[] = [
  {rule: 'Uniform (100%)', visionOnlyAcc: 25.1, standardAcc: 35.9, roiPrecision: 0.24, bgLeakage: 0.76},
  {rule: 'Attention Mass', visionOnlyAcc: 28.4, standardAcc: 37.9, roiPrecision: 0.61, bgLeakage: 0.31},
  {rule: 'Perturbation Drop', visionOnlyAcc: 29.7, standardAcc: 38.6, roiPrecision: 0.72, bgLeakage: 0.23},
  {rule: 'Hybrid (0.5 / 0.5)', visionOnlyAcc: 30.6, standardAcc: 39.4, roiPrecision: 0.79, bgLeakage: 0.16},
];

export const ABLATION_B_TOPK: AblationTopKPoint[] = [
  {topK: 15, tau03: 26.2, tau07: 27.1, tau12: 26.8, computePct: 15},
  {topK: 25, tau03: 28.5, tau07: 29.4, tau12: 28.7, computePct: 25},
  {topK: 35, tau03: 29.6, tau07: 30.6, tau12: 29.5, computePct: 35},
  {topK: 50, tau03: 28.9, tau07: 29.3, tau12: 28.4, computePct: 50},
  {topK: 75, tau03: 27.2, tau07: 27.4, tau12: 26.6, computePct: 75},
  {topK: 100, tau03: 25.6, tau07: 25.1, tau12: 25.1, computePct: 100},
];

export const ABLATION_C_BUDGET: AblationBudgetPoint[] = [
  {steps: 250, uniformVisionOnly: 22.3, salientVisionOnly: 23.9, uniformStd: 32.1, salientStd: 33.8},
  {steps: 500, uniformVisionOnly: 23.1, salientVisionOnly: 26.2, uniformStd: 33.4, salientStd: 35.9},
  {steps: 1000, uniformVisionOnly: 24.2, salientVisionOnly: 28.8, uniformStd: 34.7, salientStd: 37.9},
  {steps: 2000, uniformVisionOnly: 25.1, salientVisionOnly: 30.6, uniformStd: 35.9, salientStd: 39.4},
  {steps: 4000, uniformVisionOnly: 25.8, salientVisionOnly: 31.8, uniformStd: 36.7, salientStd: 40.3},
];

export const FAILURE_SUMMARY: FailureSummaryRow[] = [
  {
    model: 'Base Student',
    totalErrors: 235,
    ocrMissPct: 46.8,
    reasoningErrorPct: 18.7,
    modalityShortcutPct: 24.3,
    optionParsePct: 10.2,
  },
  {
    model: 'Uniform KD',
    totalErrors: 204,
    ocrMissPct: 44.2,
    reasoningErrorPct: 21.1,
    modalityShortcutPct: 26.5,
    optionParsePct: 8.2,
  },
  {
    model: 'Salient-Token KD',
    totalErrors: 173,
    ocrMissPct: 31.8,
    reasoningErrorPct: 41.6,
    modalityShortcutPct: 14.2,
    optionParsePct: 12.4,
  },
];

export const FAILURE_CASES: FailureCase[] = [
  {
    id: 'fc_1',
    sampleId: 'mmmu_pro_vis_0184',
    dataset: 'MMMU-Pro',
    split: 'Vision-Only',
    model: 'Uniform KD',
    category: 'Visual Perception / OCR Miss',
    subject: 'Electrical Engineering',
    goldOption: 'E',
    predictedOption: 'A',
    visualRoiRecall: 0.22,
    textPriorConfidence: 0.41,
    promptExcerpt: 'Read R3 (10kΩ) vs R1 (1kΩ) inside rendered Wheatstone diagram.',
    diagnosis: 'Student misread "10kΩ" as "1kΩ" under uniform visual patch weighting, defaulting to symmetric 1:1 bridge ratio.',
  },
  {
    id: 'fc_2',
    sampleId: 'mmmu_pro_vis_0412',
    dataset: 'MMMU-Pro',
    split: 'Vision-Only',
    model: 'Uniform KD',
    category: 'Modality Shortcut / Prior',
    subject: 'Physics',
    goldOption: 'C',
    predictedOption: 'G',
    visualRoiRecall: 0.18,
    textPriorConfidence: 0.86,
    promptExcerpt: 'Two-mass inclined pulley static balance with labeled 30° wedge.',
    diagnosis: 'Student ignored 30° angle arc and predicted m2 = m1 (8.0 kg) based on common textbook Atwood machine prior.',
  },
  {
    id: 'fc_3',
    sampleId: 'mmmu_pro_std_0097',
    dataset: 'MMMU-Pro',
    split: 'Standard',
    model: 'Base Student',
    category: 'Modality Shortcut / Prior',
    subject: 'Chemistry',
    goldOption: 'F',
    predictedOption: 'D',
    visualRoiRecall: 0.27,
    textPriorConfidence: 0.79,
    promptExcerpt: 'Determine reverse catalyzed activation energy from reaction energy curve.',
    diagnosis: 'Base student echoed forward Ea(cat) = 90 kJ/mol from text heuristic instead of adding |ΔH| = 40 kJ/mol read from diagram.',
  },
  {
    id: 'fc_4',
    sampleId: 'mmmu_pro_vis_0651',
    dataset: 'MMMU-Pro',
    split: 'Vision-Only',
    model: 'Salient-Token KD',
    category: 'Reasoning Step Error',
    subject: 'Mechanical Engineering',
    goldOption: 'H',
    predictedOption: 'D',
    visualRoiRecall: 0.84,
    textPriorConfidence: 0.34,
    promptExcerpt: 'Compute bending moment from cantilevered beam load diagram.',
    diagnosis: 'All load labels (12 kN, 2.5 m) were correctly grounded in top-K visual patches, but student inverted lever-arm sign on final sum.',
  },
  {
    id: 'fc_5',
    sampleId: 'chartqa_0319',
    dataset: 'ChartQA-Pro',
    split: 'Standard',
    model: 'Uniform KD',
    category: 'Visual Perception / OCR Miss',
    subject: 'Analytical Chemistry',
    goldOption: 'C',
    predictedOption: 'B',
    visualRoiRecall: 0.31,
    textPriorConfidence: 0.48,
    promptExcerpt: 'Difference between peak bars in 370–420 nm and 310–360 nm bands.',
    diagnosis: 'Trendline markers partially overlapped bar value labels; uniform attention diluted alignment on numeric "1.05" and "0.85".',
  },
  {
    id: 'fc_6',
    sampleId: 'mmmu_pro_vis_0823',
    dataset: 'MMMU-Pro',
    split: 'Vision-Only',
    model: 'Salient-Token KD',
    category: 'Option Parsing Error',
    subject: 'Organic Chemistry',
    goldOption: 'I',
    predictedOption: 'None',
    visualRoiRecall: 0.77,
    textPriorConfidence: 0.29,
    promptExcerpt: '10-choice embedded stereochemistry inversion problem.',
    diagnosis: 'Student derived correct substituent priority in chain-of-thought but truncated before emitting "Answer: I" due to 512-token cap.',
  },
  {
    id: 'fc_7',
    sampleId: 'mmmu_pro_vis_0911',
    dataset: 'MMMU-Pro',
    split: 'Vision-Only',
    model: 'Base Student',
    category: 'Visual Perception / OCR Miss',
    subject: 'Biology',
    goldOption: 'D',
    predictedOption: 'B',
    visualRoiRecall: 0.19,
    textPriorConfidence: 0.55,
    promptExcerpt: 'Identify enzyme kinetics Km shift on double-reciprocal Lineweaver-Burk plot.',
    diagnosis: 'Tiny intercept labels on negative x-axis were missed by uncalibrated visual projector.',
  },
  {
    id: 'fc_8',
    sampleId: 'mmmu_pro_std_0514',
    dataset: 'MMMU-Pro',
    split: 'Standard',
    model: 'Salient-Token KD',
    category: 'Visual Perception / OCR Miss',
    subject: 'Computer Architecture',
    goldOption: 'G',
    predictedOption: 'E',
    visualRoiRecall: 0.39,
    textPriorConfidence: 0.38,
    promptExcerpt: 'Trace 4-stage pipeline hazard stalls across dense clock-cycle table.',
    diagnosis: 'Top-K=35% pruned two peripheral rightmost cycle columns (cycles 9–10), causing off-by-one stall count.',
  },
];
