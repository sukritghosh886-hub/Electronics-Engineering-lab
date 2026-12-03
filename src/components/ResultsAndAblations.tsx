import React, {useState} from 'react';
import {
  ABLATION_A_RULES,
  ABLATION_B_TOPK,
  ABLATION_C_BUDGET,
  BENCHMARK_RESULTS,
} from '../data/researchData';

type AblationKey = 'rule' | 'topk' | 'budget';

export const ResultsAndAblations: React.FC = () => {
  const [activeAblation, setActiveAblation] = useState<AblationKey>('rule');
  const [hoveredTopKIdx, setHoveredTopKIdx] = useState<number>(2); // default 35% sweet spot
  const [hoveredBudgetIdx, setHoveredBudgetIdx] = useState<number>(3); // default 2000 steps

  const topKPoint = ABLATION_B_TOPK[hoveredTopKIdx] ?? ABLATION_B_TOPK[2];
  const budgetPoint = ABLATION_C_BUDGET[hoveredBudgetIdx] ?? ABLATION_C_BUDGET[3];

  // SVG coordinate helpers for Ablation B (Top-K Sweep)
  const chartW = 680;
  const chartH = 260;
  const padL = 52;
  const padR = 24;
  const padT = 22;
  const padB = 38;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  const mapTopKX = (idx: number) =>
    padL + (idx / Math.max(ABLATION_B_TOPK.length - 1, 1)) * plotW;
  const mapTopKY = (val: number) => {
    const minY = 24;
    const maxY = 32;
    return padT + ((maxY - val) / (maxY - minY)) * plotH;
  };

  const mapBudgetX = (idx: number) =>
    padL + (idx / Math.max(ABLATION_C_BUDGET.length - 1, 1)) * plotW;
  const mapBudgetY = (val: number) => {
    const minY = 20;
    const maxY = 42;
    return padT + ((maxY - val) / (maxY - minY)) * plotH;
  };

  const makePolyline = (points: Array<{x: number; y: number}>) =>
    points.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');

  return (
    <section className="mx-auto max-w-[1440px] px-6 py-8 space-y-10">
      {/* Section Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-slate-200 pb-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2 text-xs font-mono text-slate-500">
            <span>Quantitative Evaluation</span>
            <span aria-hidden="true">·</span>
            <span>MMMU-Pro / AI2D / ChartQA-Pro</span>
            <span aria-hidden="true">·</span>
            <span>Seed 42</span>
          </div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Benchmark Performance & Single-Variable Ablations
          </h1>
        </div>
        <p className="text-xs text-slate-600 max-w-md">
          All student checkpoints are trained under identical 2,000-step LoRA compute budgets.
          Salient-Token KD delivers the largest margin on MMMU-Pro Vision-Only (+5.5 pp).
        </p>
      </div>

      {/* Main Quantitative Benchmark Matrix */}
      <div className="border border-slate-200 bg-white rounded-lg overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3.5 bg-slate-50/70">
          <h2 className="text-sm font-semibold text-slate-900">
            Main Comparison Across Standard & Vision-Only Settings
          </h2>
          <span className="text-xs font-mono text-slate-500">
            Reference Benchmark Profile (Accuracy % · Token Cost)
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/40 text-xs font-medium text-slate-600">
                <th className="py-3 px-5">Model / Method</th>
                <th className="py-3 px-4">Role</th>
                <th className="py-3 px-4 text-right">MMMU-Pro Std</th>
                <th className="py-3 px-4 text-right">MMMU-Pro Vision-Only</th>
                <th className="py-3 px-4 text-right">AI2D</th>
                <th className="py-3 px-4 text-right">ChartQA-Pro</th>
                <th className="py-3 px-4 text-right">Active Vis. Tokens</th>
                <th className="py-3 px-4 text-right">Step TFLOPs</th>
                <th className="py-3 px-5 text-right">Eval Tok / Item</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-sm">
              {BENCHMARK_RESULTS.map((row) => {
                const isProposed = row.role === 'Proposed';
                return (
                  <tr
                    key={row.id}
                    className={isProposed ? 'bg-blue-50/35 font-medium' : 'bg-white'}
                  >
                    <td className="py-3.5 px-5 text-slate-900">{row.model}</td>
                    <td className="py-3.5 px-4 text-xs font-mono text-slate-600">{row.role}</td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-900">
                      {row.mmmuProStandard.toFixed(1)}%
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-900">
                      <span className={isProposed ? 'text-blue-700 font-semibold' : ''}>
                        {row.mmmuProVisionOnly.toFixed(1)}%
                      </span>
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-800">
                      {row.ai2d.toFixed(1)}%
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-800">
                      {row.chartQaPro.toFixed(1)}%
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {row.activeVisualTokens} ({row.activeTokenPct}%)
                    </td>
                    <td className="py-3.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {row.stepTflops.toFixed(1)}
                    </td>
                    <td className="py-3.5 px-5 text-right font-mono tabular-nums text-slate-700">
                      {row.evalTokensPerSample}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Single-Variable Ablation Studio */}
      <div className="border border-slate-200 bg-white rounded-lg p-6 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-100 pb-4">
          <div className="space-y-1">
            <h2 className="text-base font-semibold text-slate-900">
              Single-Variable Ablation Curves
            </h2>
            <p className="text-xs text-slate-600">
              Each sweep holds all other hyperparameters constant (Seed 42).
            </p>
          </div>

          <div
            role="tablist"
            aria-label="Single-variable ablation selector"
            className="flex items-center gap-1 p-1 bg-slate-100 rounded-md self-start sm:self-auto"
          >
            {(
              [
                {id: 'rule', label: 'A. Scoring Rule'},
                {id: 'topk', label: 'B. Top-K & τ'},
                {id: 'budget', label: 'C. Step Budget'},
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                role="tab"
                type="button"
                aria-selected={activeAblation === tab.id}
                onClick={() => setActiveAblation(tab.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded whitespace-nowrap transition-colors ${
                  activeAblation === tab.id
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        {/* Ablation A: Salience Scoring Rule */}
        {activeAblation === 'rule' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-8 space-y-3">
              <div className="text-xs font-mono text-slate-500">
                MMMU-Pro Accuracy (%) & ROI Precision@R across Scoring Rules (fixed K=35%, τ=0.7)
              </div>
              <div className="space-y-4 pt-2">
                {ABLATION_A_RULES.map((item) => {
                  const isHybrid = item.rule.startsWith('Hybrid');
                  return (
                    <div
                      key={item.rule}
                      className={`rounded-md border p-3.5 ${
                        isHybrid ? 'border-blue-200 bg-blue-50/30' : 'border-slate-200 bg-white'
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                        <span className="text-sm font-medium text-slate-900">{item.rule}</span>
                        <div className="flex items-center gap-4 text-xs font-mono tabular-nums">
                          <span className="text-blue-700 font-semibold">
                            Vision-Only: {item.visionOnlyAcc.toFixed(1)}%
                          </span>
                          <span className="text-slate-700">
                            Std: {item.standardAcc.toFixed(1)}%
                          </span>
                          <span className="text-emerald-700">
                            ROI Prec: {item.roiPrecision.toFixed(2)}
                          </span>
                        </div>
                      </div>
                      <div className="grid grid-cols-2 gap-2">
                        <div className="space-y-1">
                          <div className="h-2.5 w-full rounded-xs bg-slate-100 overflow-hidden">
                            <div
                              className="h-full bg-blue-600"
                              style={{width: `${(item.visionOnlyAcc / 45) * 100}%`}}
                            />
                          </div>
                        </div>
                        <div className="space-y-1">
                          <div className="h-2.5 w-full rounded-xs bg-slate-100 overflow-hidden">
                            <div
                              className="h-full bg-emerald-600"
                              style={{width: `${item.roiPrecision * 100}%`}}
                            />
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="lg:col-span-4 border border-slate-200 rounded-md p-4 bg-slate-50/70 space-y-3">
              <h3 className="text-xs font-semibold text-slate-900">Ablation A Finding</h3>
              <p className="text-xs leading-relaxed text-slate-600">
                Perturbation drop outperforms attention mass alone (+1.3 pp Vision-Only) because
                decoder attention still leaks onto border frames and titles. Combining both signals
                (0.5 / 0.5) raises ROI Precision@R to <span className="font-mono font-semibold">0.79</span>{' '}
                and achieves peak <span className="font-mono font-semibold">30.6%</span> Vision-Only accuracy.
              </p>
            </div>
          </div>
        )}

        {/* Ablation B: Top-K & Temperature Sweep */}
        {activeAblation === 'topk' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-8 space-y-2">
              <div className="flex items-center justify-between text-xs font-mono text-slate-500">
                <span>MMMU-Pro Vision-Only Accuracy (%) vs Top-K Ratio</span>
                <span>Hover data columns to inspect τ curves</span>
              </div>

              <svg
                viewBox={`0 0 ${chartW} ${chartH}`}
                className="w-full h-auto border border-slate-200 rounded-md bg-white"
                role="img"
                aria-label="Top-K ratio and temperature ablation curve"
              >
                {/* Horizontal gridlines */}
                {[24, 26, 28, 30, 32].map((tick) => {
                  const y = mapTopKY(tick);
                  return (
                    <g key={tick}>
                      <line
                        x1={padL}
                        x2={chartW - padR}
                        y1={y}
                        y2={y}
                        stroke="#E2E8F0"
                        strokeWidth={1}
                      />
                      <text
                        x={padL - 8}
                        y={y + 4}
                        textAnchor="end"
                        className="fill-slate-500 text-[10px] font-mono"
                      >
                        {tick}%
                      </text>
                    </g>
                  );
                })}

                {/* Crosshair vertical line */}
                <line
                  x1={mapTopKX(hoveredTopKIdx)}
                  x2={mapTopKX(hoveredTopKIdx)}
                  y1={padT}
                  y2={chartH - padB}
                  stroke="#94A3B8"
                  strokeDasharray="3 3"
                  strokeWidth={1}
                />

                {/* Series: tau=0.3 (dashed amber) */}
                <polyline
                  fill="none"
                  stroke="#D97706"
                  strokeWidth={2}
                  strokeDasharray="5 3"
                  points={makePolyline(
                    ABLATION_B_TOPK.map((p, i) => ({x: mapTopKX(i), y: mapTopKY(p.tau03)})),
                  )}
                />

                {/* Series: tau=1.2 (slate) */}
                <polyline
                  fill="none"
                  stroke="#64748B"
                  strokeWidth={2}
                  points={makePolyline(
                    ABLATION_B_TOPK.map((p, i) => ({x: mapTopKX(i), y: mapTopKY(p.tau12)})),
                  )}
                />

                {/* Series: tau=0.7 (solid primary cobalt) */}
                <polyline
                  fill="none"
                  stroke="#2563EB"
                  strokeWidth={2.5}
                  points={makePolyline(
                    ABLATION_B_TOPK.map((p, i) => ({x: mapTopKX(i), y: mapTopKY(p.tau07)})),
                  )}
                />

                {/* Interactive columns & points */}
                {ABLATION_B_TOPK.map((p, idx) => {
                  const cx = mapTopKX(idx);
                  const isHovered = idx === hoveredTopKIdx;
                  return (
                    <g
                      key={p.topK}
                      onMouseEnter={() => setHoveredTopKIdx(idx)}
                      onClick={() => setHoveredTopKIdx(idx)}
                      className="cursor-pointer"
                    >
                      <rect
                        x={cx - 32}
                        y={padT}
                        width={64}
                        height={plotH + 24}
                        fill="transparent"
                      />
                      <circle
                        cx={cx}
                        cy={mapTopKY(p.tau07)}
                        r={isHovered ? 5.5 : 3.5}
                        fill="#2563EB"
                        stroke="#FFFFFF"
                        strokeWidth={1.5}
                      />
                      <circle
                        cx={cx}
                        cy={mapTopKY(p.tau03)}
                        r={isHovered ? 4.5 : 3}
                        fill="#D97706"
                        stroke="#FFFFFF"
                        strokeWidth={1}
                      />
                      <circle
                        cx={cx}
                        cy={mapTopKY(p.tau12)}
                        r={isHovered ? 4.5 : 3}
                        fill="#64748B"
                        stroke="#FFFFFF"
                        strokeWidth={1}
                      />
                      <text
                        x={cx}
                        y={chartH - 12}
                        textAnchor="middle"
                        className={`text-[10px] font-mono ${
                          isHovered ? 'fill-blue-700 font-semibold' : 'fill-slate-500'
                        }`}
                      >
                        K={p.topK}%
                      </text>
                    </g>
                  );
                })}
              </svg>

              <div className="flex flex-wrap items-center gap-5 text-xs font-mono text-slate-600 pt-1">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-blue-600 inline-block" /> τ = 0.7 (Proposed)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-amber-600 inline-block" /> τ = 0.3 (Sharp)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-slate-500 inline-block" /> τ = 1.2 (Diffuse)
                </span>
              </div>
            </div>

            <div className="lg:col-span-4 border border-slate-200 rounded-md p-4 bg-slate-50/70 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold text-slate-900">Crosshair Readout</h3>
                <span className="font-mono text-xs text-blue-700 font-semibold">
                  Top-K = {topKPoint.topK}%
                </span>
              </div>
              <dl className="space-y-2 text-xs font-mono tabular-nums">
                <div className="flex justify-between">
                  <dt className="text-slate-600">τ = 0.7 Accuracy</dt>
                  <dd className="font-semibold text-blue-700">{topKPoint.tau07.toFixed(1)}%</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-600">τ = 0.3 Accuracy</dt>
                  <dd className="text-slate-800">{topKPoint.tau03.toFixed(1)}%</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-600">τ = 1.2 Accuracy</dt>
                  <dd className="text-slate-800">{topKPoint.tau12.toFixed(1)}%</dd>
                </div>
                <div className="flex justify-between border-t border-slate-200 pt-2">
                  <dt className="text-slate-600">Active Visual Budget</dt>
                  <dd className="text-slate-900">{topKPoint.computePct}%</dd>
                </div>
              </dl>
              <p className="text-xs text-slate-600 leading-relaxed pt-1">
                K=15% over-prunes secondary chart legends; K=35% at τ=0.7 retains causal labels
                while discarding 65% empty margin tokens.
              </p>
            </div>
          </div>
        )}

        {/* Ablation C: Training Budget / Step Convergence */}
        {activeAblation === 'budget' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-8 space-y-2">
              <div className="flex items-center justify-between text-xs font-mono text-slate-500">
                <span>MMMU-Pro Accuracy (%) Across Training Step Budget (250 → 4000)</span>
                <span>Hover step columns to inspect delta</span>
              </div>

              <svg
                viewBox={`0 0 ${chartW} ${chartH}`}
                className="w-full h-auto border border-slate-200 rounded-md bg-white"
                role="img"
                aria-label="Training step budget ablation chart"
              >
                {[22, 27, 32, 37, 42].map((tick) => {
                  const y = mapBudgetY(tick);
                  return (
                    <g key={tick}>
                      <line
                        x1={padL}
                        x2={chartW - padR}
                        y1={y}
                        y2={y}
                        stroke="#E2E8F0"
                        strokeWidth={1}
                      />
                      <text
                        x={padL - 8}
                        y={y + 4}
                        textAnchor="end"
                        className="fill-slate-500 text-[10px] font-mono"
                      >
                        {tick}%
                      </text>
                    </g>
                  );
                })}

                <line
                  x1={mapBudgetX(hoveredBudgetIdx)}
                  x2={mapBudgetX(hoveredBudgetIdx)}
                  y1={padT}
                  y2={chartH - padB}
                  stroke="#94A3B8"
                  strokeDasharray="3 3"
                  strokeWidth={1}
                />

                {/* Salient Standard */}
                <polyline
                  fill="none"
                  stroke="#0284C7"
                  strokeWidth={2}
                  strokeDasharray="4 3"
                  points={makePolyline(
                    ABLATION_C_BUDGET.map((p, i) => ({
                      x: mapBudgetX(i),
                      y: mapBudgetY(p.salientStd),
                    })),
                  )}
                />

                {/* Uniform Standard */}
                <polyline
                  fill="none"
                  stroke="#94A3B8"
                  strokeWidth={1.75}
                  strokeDasharray="4 3"
                  points={makePolyline(
                    ABLATION_C_BUDGET.map((p, i) => ({
                      x: mapBudgetX(i),
                      y: mapBudgetY(p.uniformStd),
                    })),
                  )}
                />

                {/* Salient Vision-Only (Solid primary) */}
                <polyline
                  fill="none"
                  stroke="#2563EB"
                  strokeWidth={2.5}
                  points={makePolyline(
                    ABLATION_C_BUDGET.map((p, i) => ({
                      x: mapBudgetX(i),
                      y: mapBudgetY(p.salientVisionOnly),
                    })),
                  )}
                />

                {/* Uniform Vision-Only */}
                <polyline
                  fill="none"
                  stroke="#475569"
                  strokeWidth={2}
                  points={makePolyline(
                    ABLATION_C_BUDGET.map((p, i) => ({
                      x: mapBudgetX(i),
                      y: mapBudgetY(p.uniformVisionOnly),
                    })),
                  )}
                />

                {ABLATION_C_BUDGET.map((p, idx) => {
                  const cx = mapBudgetX(idx);
                  const isHovered = idx === hoveredBudgetIdx;
                  return (
                    <g
                      key={p.steps}
                      onMouseEnter={() => setHoveredBudgetIdx(idx)}
                      onClick={() => setHoveredBudgetIdx(idx)}
                      className="cursor-pointer"
                    >
                      <rect
                        x={cx - 40}
                        y={padT}
                        width={80}
                        height={plotH + 24}
                        fill="transparent"
                      />
                      <circle
                        cx={cx}
                        cy={mapBudgetY(p.salientVisionOnly)}
                        r={isHovered ? 5.5 : 3.5}
                        fill="#2563EB"
                        stroke="#FFFFFF"
                        strokeWidth={1.5}
                      />
                      <circle
                        cx={cx}
                        cy={mapBudgetY(p.uniformVisionOnly)}
                        r={isHovered ? 4.5 : 3}
                        fill="#475569"
                        stroke="#FFFFFF"
                        strokeWidth={1}
                      />
                      <text
                        x={cx}
                        y={chartH - 12}
                        textAnchor="middle"
                        className={`text-[10px] font-mono ${
                          isHovered ? 'fill-blue-700 font-semibold' : 'fill-slate-500'
                        }`}
                      >
                        {p.steps} steps
                      </text>
                    </g>
                  );
                })}
              </svg>

              <div className="flex flex-wrap items-center gap-5 text-xs font-mono text-slate-600 pt-1">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-blue-600 inline-block" /> Salient KD (Vision-Only)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-slate-600 inline-block" /> Uniform KD (Vision-Only)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-4 bg-sky-600 inline-block" /> Salient KD (Std)
                </span>
              </div>
            </div>

            <div className="lg:col-span-4 border border-slate-200 rounded-md p-4 bg-slate-50/70 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold text-slate-900">Step Budget Readout</h3>
                <span className="font-mono text-xs text-blue-700 font-semibold">
                  {budgetPoint.steps} steps
                </span>
              </div>
              <dl className="space-y-2 text-xs font-mono tabular-nums">
                <div className="flex justify-between">
                  <dt className="text-slate-600">Salient Vision-Only</dt>
                  <dd className="font-semibold text-blue-700">
                    {budgetPoint.salientVisionOnly.toFixed(1)}%
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-600">Uniform Vision-Only</dt>
                  <dd className="text-slate-800">{budgetPoint.uniformVisionOnly.toFixed(1)}%</dd>
                </div>
                <div className="flex justify-between border-t border-slate-200 pt-2">
                  <dt className="text-slate-600">Vision-Only Gain</dt>
                  <dd className="font-semibold text-emerald-700">
                    +{(budgetPoint.salientVisionOnly - budgetPoint.uniformVisionOnly).toFixed(1)} pp
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-600">Standard Gain</dt>
                  <dd className="font-semibold text-emerald-700">
                    +{(budgetPoint.salientStd - budgetPoint.uniformStd).toFixed(1)} pp
                  </dd>
                </div>
              </dl>
              <p className="text-xs text-slate-600 leading-relaxed pt-1">
                Salient-Token KD reaches Uniform KD's full 2,000-step Vision-Only performance (25.1%)
                in ~750 steps (2.67× faster sample efficiency).
              </p>
            </div>
          </div>
        )}
      </div>
    </section>
  );
};
