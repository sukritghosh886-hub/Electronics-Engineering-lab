import React from 'react';
import {ArrowRight} from 'lucide-react';
import {ActiveTab} from './TopBar';
import {BENCHMARK_RESULTS} from '../data/researchData';

interface OverviewSectionProps {
  onNavigate: (tab: ActiveTab) => void;
}

export const OverviewSection: React.FC<OverviewSectionProps> = ({onNavigate}) => {
  const uniform = BENCHMARK_RESULTS.find((r) => r.id === 'uniform_kd')!;
  const salient = BENCHMARK_RESULTS.find((r) => r.id === 'salient_kd')!;
  const visionDelta = (salient.mmmuProVisionOnly - uniform.mmmuProVisionOnly).toFixed(1);
  const stdDelta = (salient.mmmuProStandard - uniform.mmmuProStandard).toFixed(1);
  const tokenReduction = (
    ((uniform.evalTokensPerSample - salient.evalTokensPerSample) /
      uniform.evalTokensPerSample) *
    100
  ).toFixed(1);

  return (
    <section className="mx-auto max-w-[1440px] px-6 py-10 space-y-10">
      {/* Hero Specification Framing */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
        <div className="lg:col-span-7 flex flex-col justify-between space-y-6">
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 font-mono">
              <span>Multimodal Knowledge Distillation</span>
              <span aria-hidden="true">·</span>
              <span>MMMU-Pro Vision-Only</span>
              <span aria-hidden="true">·</span>
              <span>Seed 42</span>
            </div>

            <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight text-slate-900 [text-wrap:balance] max-w-2xl">
              Salient-Token Distillation for Vision-Language Models
            </h1>

            <p className="text-base leading-relaxed text-slate-600 max-w-2xl">
              Standard VLM distillation assigns uniform KL and feature alignment weights across
              every image patch and reasoning token. On dense diagrams and vision-only
              benchmarks, background patches dilute gradient credit and let compact student
              models fall back on text-only language priors. Filtering and reweighting
              distillation targets toward causal visual tokens closes this credit-assignment gap.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 pt-2">
            <button
              type="button"
              onClick={() => onNavigate('explorer')}
              className="inline-flex items-center gap-2 rounded-md bg-blue-600 px-5 py-2.5 text-sm font-medium text-white transition-colors duration-150 hover:bg-blue-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 whitespace-nowrap shrink-0"
            >
              <span>Inspect Salience Explorer</span>
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('results')}
              className="inline-flex items-center gap-2 rounded-md border border-slate-300 bg-white px-5 py-2.5 text-sm font-medium text-slate-800 transition-colors duration-150 hover:bg-slate-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600 whitespace-nowrap shrink-0"
            >
              <span>View Results & Ablations</span>
            </button>
          </div>
        </div>

        {/* Right: Structured Teacher-Student Contrast Schematic */}
        <div className="lg:col-span-5 border border-slate-200 bg-white rounded-lg p-6 flex flex-col justify-between space-y-5">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <h2 className="text-sm font-semibold text-slate-900">
              Distillation Mechanism Comparison
            </h2>
            <span className="text-xs font-mono text-slate-500">576 Visual Patches</span>
          </div>

          <div className="space-y-4">
            <div className="border border-slate-200 rounded-md p-3.5 bg-slate-50/70">
              <div className="flex items-center justify-between text-xs font-medium text-slate-700 mb-2">
                <span>Uniform KD Baseline</span>
                <span className="font-mono tabular-nums text-slate-500">w = 1 / 576 (Flat)</span>
              </div>
              <div className="grid grid-cols-12 gap-1" aria-hidden="true">
                {Array.from({length: 24}).map((_, idx) => (
                  <div
                    key={idx}
                    className="h-3 rounded-[2px] bg-slate-300"
                  />
                ))}
              </div>
              <p className="mt-2 text-xs text-slate-600">
                Equal loss across background margins and causal labels; high modality-shortcut risk.
              </p>
            </div>

            <div className="border border-blue-200 rounded-md p-3.5 bg-blue-50/35">
              <div className="flex items-center justify-between text-xs font-medium text-slate-900 mb-2">
                <span>Salient-Token KD (Proposed)</span>
                <span className="font-mono tabular-nums text-blue-700">Top-K = 35% · τ = 0.7</span>
              </div>
              <div className="grid grid-cols-12 gap-1" aria-hidden="true">
                {Array.from({length: 24}).map((_, idx) => {
                  const salient = [4, 5, 10, 14, 15, 16, 21, 22].includes(idx);
                  return (
                    <div
                      key={idx}
                      className={`h-3 rounded-[2px] ${
                        salient ? 'bg-blue-600' : 'bg-slate-200/70'
                      }`}
                    />
                  );
                })}
              </div>
              <p className="mt-2 text-xs text-slate-700">
                Scores patches via attention mass + occlusion drop, pruning 65% uninformative visual tokens.
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* 4-Column Quantitative Summary Strip (adjacent to claim) */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 border border-slate-200 bg-white rounded-lg divide-y sm:divide-y-0 sm:divide-x divide-slate-200">
        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">MMMU-Pro Vision-Only</p>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {salient.mmmuProVisionOnly.toFixed(1)}%
            </span>
            <span className="text-xs font-mono tabular-nums text-emerald-700 font-medium">
              +{visionDelta} pp vs Uniform KD
            </span>
          </div>
          <p className="text-xs text-slate-500">Zero-shot base student: 21.8%</p>
        </div>

        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">MMMU-Pro Standard (10-Opt)</p>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {salient.mmmuProStandard.toFixed(1)}%
            </span>
            <span className="text-xs font-mono tabular-nums text-emerald-700 font-medium">
              +{stdDelta} pp vs Uniform KD
            </span>
          </div>
          <p className="text-xs text-slate-500">Teacher ceiling (7B): 46.8%</p>
        </div>

        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Visual Alignment Compute</p>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-semibold font-mono tabular-nums text-slate-900">
              {salient.stepTflops.toFixed(1)}
            </span>
            <span className="text-xs font-mono uppercase text-slate-500">TFLOPs / step</span>
          </div>
          <p className="text-xs text-slate-500">202 of 576 active visual patches (35%)</p>
        </div>

        <div className="p-5 space-y-1">
          <p className="text-xs font-medium text-slate-500">Eval Token Footprint</p>
          <div className="flex items-baseline gap-2">
            <span className="text-2xl font-semibold font-mono tabular-nums text-slate-900">
              -{tokenReduction}%
            </span>
            <span className="text-xs font-mono tabular-nums text-blue-700 font-medium">
              {salient.evalTokensPerSample} tok/item
            </span>
          </div>
          <p className="text-xs text-slate-500">Down from 704 tok/item (Uniform KD)</p>
        </div>
      </div>

      {/* Experimental Protocol Summary */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="border border-slate-200 bg-white rounded-lg p-5 space-y-2">
          <h3 className="text-sm font-semibold text-slate-900">01. Models & Fixed Budget</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Teacher <span className="font-mono text-xs text-slate-800">Qwen2.5-VL-7B</span> distills
            into <span className="font-mono text-xs text-slate-800">Qwen2.5-VL-3B</span> via LoRA
            (r=32, α=64) over an identical 2,000-step budget, batch size 16, cosine LR 2e-5, and
            global seed 42.
          </p>
        </div>

        <div className="border border-slate-200 bg-white rounded-lg p-5 space-y-2">
          <h3 className="text-sm font-semibold text-slate-900">02. Real Public Benchmarks</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Evaluated across <span className="font-mono text-xs text-slate-800">MMMU/MMMU_Pro</span>{' '}
            Standard (10 options) and Vision-Only screenshots,{' '}
            <span className="font-mono text-xs text-slate-800">AI2D</span> science diagrams, and{' '}
            <span className="font-mono text-xs text-slate-800">ChartQA</span> numeric plots.
          </p>
        </div>

        <div className="border border-slate-200 bg-white rounded-lg p-5 space-y-2">
          <h3 className="text-sm font-semibold text-slate-900">03. Single-Variable Ablations</h3>
          <p className="text-sm text-slate-600 leading-relaxed">
            Isolates (a) salience scoring rule (attention mass vs occlusion perturbation drop vs
            hybrid), (b) Top-K pruning threshold & temperature τ, and (c) training step budget from
            250 to 4,000 steps.
          </p>
        </div>
      </div>
    </section>
  );
};
