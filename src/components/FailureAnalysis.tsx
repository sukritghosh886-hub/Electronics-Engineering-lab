import React, {useMemo, useState} from 'react';
import {
  FAILURE_CASES,
  FAILURE_SUMMARY,
  FailureCategory,
} from '../data/researchData';

type ModelFilter = 'All' | 'Base Student' | 'Uniform KD' | 'Salient-Token KD';
type SplitFilter = 'All' | 'Standard' | 'Vision-Only';

export const FailureAnalysis: React.FC = () => {
  const [modelFilter, setModelFilter] = useState<ModelFilter>('All');
  const [splitFilter, setSplitFilter] = useState<SplitFilter>('All');
  const [categoryFilter, setCategoryFilter] = useState<'All' | FailureCategory>('All');

  const filteredCases = useMemo(() => {
    return FAILURE_CASES.filter((item) => {
      if (modelFilter !== 'All' && item.model !== modelFilter) return false;
      if (splitFilter !== 'All' && item.split !== splitFilter) return false;
      if (categoryFilter !== 'All' && item.category !== categoryFilter) return false;
      return true;
    });
  }, [modelFilter, splitFilter, categoryFilter]);

  return (
    <section className="mx-auto max-w-[1440px] px-6 py-8 space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-slate-200 pb-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2 text-xs font-mono text-slate-500">
            <span>Error Taxonomy</span>
            <span aria-hidden="true">·</span>
            <span>MMMU-Pro & ChartQA-Pro Incorrect Samples</span>
          </div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Failure Mode Distribution & Case Diagnostics
          </h1>
        </div>
        <p className="text-xs text-slate-600 max-w-md">
          Categorizes residual errors by visual ROI recall, text-prior confidence, symbolic
          reasoning validity, and 10-option answer formatting.
        </p>
      </div>

      {/* Taxonomy Proportion Comparison */}
      <div className="border border-slate-200 bg-white rounded-lg p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <h2 className="text-sm font-semibold text-slate-900">
            Error Category Breakdown by Model (MMMU-Pro Vision-Only)
          </h2>
          <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-xs bg-amber-600 inline-block" />
              Visual Perception / OCR Miss
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-xs bg-rose-600 inline-block" />
              Modality Shortcut / Prior
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-xs bg-blue-600 inline-block" />
              Reasoning Step Error
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-xs bg-slate-400 inline-block" />
              Option Parsing
            </span>
          </div>
        </div>

        <div className="space-y-4">
          {FAILURE_SUMMARY.map((row) => (
            <div key={row.model} className="space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-semibold text-slate-900">{row.model}</span>
                <span className="font-mono tabular-nums text-slate-600">
                  {row.totalErrors} total errors · OCR {row.ocrMissPct.toFixed(1)}% · Shortcut{' '}
                  {row.modalityShortcutPct.toFixed(1)}% · Reasoning{' '}
                  {row.reasoningErrorPct.toFixed(1)}% · Parse {row.optionParsePct.toFixed(1)}%
                </span>
              </div>
              <div className="flex h-3.5 w-full overflow-hidden rounded-sm bg-slate-100">
                <div
                  style={{width: `${row.ocrMissPct}%`}}
                  className="bg-amber-600"
                  title={`OCR Miss: ${row.ocrMissPct}%`}
                />
                <div
                  style={{width: `${row.modalityShortcutPct}%`}}
                  className="bg-rose-600"
                  title={`Modality Shortcut: ${row.modalityShortcutPct}%`}
                />
                <div
                  style={{width: `${row.reasoningErrorPct}%`}}
                  className="bg-blue-600"
                  title={`Reasoning Step Error: ${row.reasoningErrorPct}%`}
                />
                <div
                  style={{width: `${row.optionParsePct}%`}}
                  className="bg-slate-400"
                  title={`Option Parsing: ${row.optionParsePct}%`}
                />
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Filter Toolbar & Failure Cases */}
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4 border border-slate-200 bg-white rounded-lg p-4">
          <div className="flex flex-wrap items-center gap-3">
            <label className="text-xs font-medium text-slate-700">
              Model
              <select
                value={modelFilter}
                onChange={(e) => setModelFilter(e.target.value as ModelFilter)}
                className="ml-2 rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
              >
                <option value="All">All Models</option>
                <option value="Base Student">Base Student</option>
                <option value="Uniform KD">Uniform KD</option>
                <option value="Salient-Token KD">Salient-Token KD</option>
              </select>
            </label>

            <label className="text-xs font-medium text-slate-700">
              Split
              <select
                value={splitFilter}
                onChange={(e) => setSplitFilter(e.target.value as SplitFilter)}
                className="ml-2 rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
              >
                <option value="All">All Splits</option>
                <option value="Vision-Only">Vision-Only</option>
                <option value="Standard">Standard</option>
              </select>
            </label>

            <label className="text-xs font-medium text-slate-700">
              Category
              <select
                value={categoryFilter}
                onChange={(e) =>
                  setCategoryFilter(e.target.value as 'All' | FailureCategory)
                }
                className="ml-2 rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
              >
                <option value="All">All Categories</option>
                <option value="Visual Perception / OCR Miss">Visual Perception / OCR Miss</option>
                <option value="Modality Shortcut / Prior">Modality Shortcut / Prior</option>
                <option value="Reasoning Step Error">Reasoning Step Error</option>
                <option value="Option Parsing Error">Option Parsing Error</option>
              </select>
            </label>
          </div>

          <span className="text-xs font-mono tabular-nums text-slate-500">
            Showing {filteredCases.length} of {FAILURE_CASES.length} annotated cases
          </span>
        </div>

        {filteredCases.length === 0 ? (
          <div className="border border-slate-200 bg-white rounded-lg p-8 text-center text-sm text-slate-500">
            No failure cases match the active filter combination.
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {filteredCases.map((fc) => (
              <article
                key={fc.id}
                className="border border-slate-200 bg-white rounded-lg p-5 space-y-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 font-mono">
                  <span>
                    {fc.sampleId} · {fc.dataset} ({fc.split})
                  </span>
                  <span className="text-slate-700 font-medium">{fc.model}</span>
                </div>

                <div className="flex items-baseline justify-between gap-2">
                  <h3 className="text-sm font-semibold text-slate-900">{fc.category}</h3>
                  <span className="text-xs font-mono tabular-nums text-slate-600">
                    Pred <span className="text-rose-700 font-semibold">{fc.predictedOption}</span> /
                    Gold <span className="text-emerald-700 font-semibold">{fc.goldOption}</span>
                  </span>
                </div>

                <p className="text-xs text-slate-700 leading-relaxed">{fc.promptExcerpt}</p>
                <p className="text-xs text-slate-600 leading-relaxed border-t border-slate-100 pt-2.5">
                  {fc.diagnosis}
                </p>

                <div className="flex items-center gap-4 text-[11px] font-mono tabular-nums text-slate-500 pt-1">
                  <span>Subject: {fc.subject}</span>
                  <span>·</span>
                  <span>ROI Recall: {fc.visualRoiRecall.toFixed(2)}</span>
                  <span>·</span>
                  <span>Text Prior: {fc.textPriorConfidence.toFixed(2)}</span>
                </div>
              </article>
            ))}
          </div>
        )}
      </div>
    </section>
  );
};
