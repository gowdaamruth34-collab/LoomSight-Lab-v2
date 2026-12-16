import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { RefreshCw, Terminal } from 'lucide-react';
import type { ExperimentResultsPayload } from '../types/inspection';

interface ResearchViewProps {
  research: (ExperimentResultsPayload & {
    datasetsDetected?: { defects: string[]; localization: string[]; material: string[] };
  }) | null;
  loading: boolean;
  onRefresh: () => void;
}

export function ResearchView({ research, loading, onRefresh }: ResearchViewProps) {
  const varyingRows = (research?.results || []).filter(
    (r) => r.testSplit === 'Varying Conditions Test'
  );
  const firstConfusion = varyingRows[0]?.confusionMatrix || research?.results[0]?.confusionMatrix;

  return (
    <div className="space-y-8">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Varying Image Conditions Research
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-3xl">
            Lightweight Deep Learning Technique for Textile Fabric Defect Classification Under Varying Image Conditions — experimental protocol, architecture benchmarks, and condition robustness metrics.
          </p>
        </div>
        <button
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 shrink-0 whitespace-nowrap"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          Reload Experiment Data
        </button>
      </div>

      {/* Controlled Experimental Conditions Protocol */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-2">
          <h2 className="text-sm font-semibold text-slate-900">
            A. Standard Conditions Baseline
          </h2>
          <ul className="text-xs text-slate-600 space-y-1.5">
            <li>· Controlled uniform illumination (brightness 85–185, uniformity ≥ 0.75)</li>
            <li>· Sharp weave texture (Laplacian variance above calibrated baseline)</li>
            <li>· Fixed perpendicular camera working distance & zero motion blur</li>
            <li>· Independent held-out test split (never seen during training)</li>
          </ul>
        </div>
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-2">
          <h2 className="text-sm font-semibold text-slate-900">
            B. Varying Image Conditions Protocol
          </h2>
          <ul className="text-xs text-slate-600 space-y-1.5">
            <li>· Low & high brightness exposure shifts + uneven directional shadows</li>
            <li>· Defocus Gaussian blur & directional motion blur</li>
            <li>· Gaussian/Poisson camera sensor noise (σ = 18)</li>
            <li>· Varying camera distance, fabric orientation, and downscaled resolution</li>
          </ul>
        </div>
      </section>

      {!research?.available ? (
        <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
          <div className="space-y-1.5">
            <h2 className="text-base font-semibold text-slate-900">
              Experimental Results Pending Training Run
            </h2>
            <p className="text-xs text-slate-600 max-w-3xl">{research?.message}</p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            <div className="p-3 rounded bg-slate-50 border border-slate-200">
              <div className="text-slate-500">datasets/defects/</div>
              <div className="mt-1 font-mono text-slate-900">
                {research?.datasetsDetected?.defects.length
                  ? research.datasetsDetected.defects.join(', ')
                  : 'No class folders detected'}
              </div>
            </div>
            <div className="p-3 rounded bg-slate-50 border border-slate-200">
              <div className="text-slate-500">datasets/localization/</div>
              <div className="mt-1 font-mono text-slate-900">
                {research?.datasetsDetected?.localization.length
                  ? research.datasetsDetected.localization.join(', ')
                  : 'No bounding-box dataset detected'}
              </div>
            </div>
            <div className="p-3 rounded bg-slate-50 border border-slate-200">
              <div className="text-slate-500">datasets/material/</div>
              <div className="mt-1 font-mono text-slate-900">
                {research?.datasetsDetected?.material.length
                  ? research.datasetsDetected.material.join(', ')
                  : 'No material dataset detected'}
              </div>
            </div>
          </div>

          <div className="bg-slate-950 text-slate-100 rounded-lg p-4 space-y-2">
            <div className="flex items-center gap-2 text-xs font-mono text-slate-400">
              <Terminal className="w-3.5 h-3.5" />
              Reproducible Python Training & Evaluation Commands (ml/)
            </div>
            <pre className="text-xs font-mono overflow-x-auto leading-relaxed text-slate-200">
{`pip install -r ml/requirements.txt
python3 ml/prepare_dataset.py --dataset datasets/defects --seed 42
python3 ml/train_classifier.py --manifest datasets/manifest.json --epochs 20 --seed 42
python3 ml/evaluate_conditions.py --manifest datasets/manifest.json --seed 42`}
            </pre>
          </div>
        </section>
      ) : (
        <>
          {/* Dataset Audit Summary */}
          {research.datasetAudit && (
            <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <h2 className="text-base font-semibold text-slate-900">
                Verified Dataset Audit (Seed {research.seed})
              </h2>
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
                <div className="p-3 rounded bg-slate-50 border border-slate-200">
                  <div className="text-slate-500">Total Valid Images</div>
                  <div className="text-lg font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                    {research.datasetAudit.totalImages}
                  </div>
                </div>
                <div className="p-3 rounded bg-slate-50 border border-slate-200">
                  <div className="text-slate-500">Duplicates Removed</div>
                  <div className="text-lg font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                    {research.datasetAudit.duplicatesRemoved}
                  </div>
                </div>
                <div className="p-3 rounded bg-slate-50 border border-slate-200">
                  <div className="text-slate-500">Corrupted Removed</div>
                  <div className="text-lg font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                    {research.datasetAudit.corruptedRemoved}
                  </div>
                </div>
                <div className="p-3 rounded bg-slate-50 border border-slate-200">
                  <div className="text-slate-500">Train / Val Split</div>
                  <div className="text-lg font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                    {research.datasetAudit.splitCounts.train} / {research.datasetAudit.splitCounts.val}
                  </div>
                </div>
                <div className="p-3 rounded bg-slate-50 border border-slate-200">
                  <div className="text-slate-500">Std / Aug / Indep Test</div>
                  <div className="text-lg font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                    {research.datasetAudit.splitCounts.testStandard} /{' '}
                    {research.datasetAudit.splitCounts.testVarying} /{' '}
                    {research.datasetAudit.splitCounts.testIndependent ?? 0}
                  </div>
                </div>
              </div>
            </section>
          )}

          {/* Architecture Comparison Table */}
          <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <h2 className="text-base font-semibold text-slate-900">
              Lightweight Architecture Benchmark (MobileNetV2 vs MobileNetV3Small vs EfficientNet-B0)
            </h2>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 font-medium">
                    <th className="py-2 pr-3">Architecture</th>
                    <th className="py-2 px-2">Training Regime</th>
                    <th className="py-2 px-2">Test Split</th>
                    <th className="py-2 px-2 text-right">Accuracy</th>
                    <th className="py-2 px-2 text-right">Precision</th>
                    <th className="py-2 px-2 text-right">Recall</th>
                    <th className="py-2 px-2 text-right">F1</th>
                    <th className="py-2 px-2 text-right">Size (MB)</th>
                    <th className="py-2 px-2 text-right">Params (M)</th>
                    <th className="py-2 pl-2 text-right">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {research.results.map((r, i) => (
                    <tr key={i} className="hover:bg-slate-50">
                      <td className="py-2.5 pr-3 font-medium text-slate-900">{r.architecture}</td>
                      <td className="py-2.5 px-2 text-slate-700">{r.conditionMode}</td>
                      <td className="py-2.5 px-2 text-slate-600">{r.testSplit}</td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                        {(r.accuracy * 100).toFixed(2)}%
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                        {(r.precision * 100).toFixed(2)}%
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                        {(r.recall * 100).toFixed(2)}%
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                        {(r.f1Score * 100).toFixed(2)}%
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                        {r.modelSizeMb}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                        {r.parametersMillions}
                      </td>
                      <td className="py-2.5 pl-2 text-right font-mono tabular-nums">
                        {r.inferenceTimeMs} ms
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Cotton vs Polyester Separate Material Evaluation */}
          {research.materialEvaluations && research.materialEvaluations.length > 0 && (
            <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Cotton vs. Polyester Cross-Material Defect Evaluation
                </h2>
                <p className="text-xs text-slate-600 mt-0.5">
                  Measures whether weave texture, surface reflectance, and fiber thickness affect defect detection separately across cotton and polyester samples.
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500 font-medium">
                      <th className="py-2 pr-3">Fabric Material</th>
                      <th className="py-2 px-2">Architecture</th>
                      <th className="py-2 px-2">Regime</th>
                      <th className="py-2 px-2">Test Set</th>
                      <th className="py-2 px-2 text-right">Samples</th>
                      <th className="py-2 px-2 text-right">Accuracy</th>
                      <th className="py-2 px-2 text-right">Precision</th>
                      <th className="py-2 px-2 text-right">Recall</th>
                      <th className="py-2 pl-2 text-right">F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {research.materialEvaluations.map((row, idx) => (
                      <tr key={idx} className="hover:bg-slate-50">
                        <td className="py-2 pr-3 font-medium text-slate-900">{row.material}</td>
                        <td className="py-2 px-2 text-slate-700">{row.architecture}</td>
                        <td className="py-2 px-2 text-slate-600">{row.conditionMode}</td>
                        <td className="py-2 px-2 text-slate-600">{row.testSplit}</td>
                        <td className="py-2 px-2 text-right font-mono tabular-nums">{row.sampleCount}</td>
                        <td className="py-2 px-2 text-right font-mono tabular-nums">
                          {(row.accuracy * 100).toFixed(2)}%
                        </td>
                        <td className="py-2 px-2 text-right font-mono tabular-nums">
                          {(row.precision * 100).toFixed(2)}%
                        </td>
                        <td className="py-2 px-2 text-right font-mono tabular-nums">
                          {(row.recall * 100).toFixed(2)}%
                        </td>
                        <td className="py-2 pl-2 text-right font-mono tabular-nums">
                          {(row.f1Score * 100).toFixed(2)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* Localization Validation Metrics (mAP & IoU) */}
          {research.localizationMetrics && (
            <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
              <h2 className="text-base font-semibold text-slate-900">
                Recorded Localizer Validation Metadata ({research.localizationMetrics.architecture})
              </h2>
              <p className="text-xs text-slate-600">
                These values are copied from the model sidecar; this classifier condition-evaluation run did not evaluate detector performance.
                {research.localizationMetricsSource
                  ? ` Source: ${research.localizationMetricsSource}`
                  : ''}
              </p>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <div className="p-3 rounded bg-slate-50 border border-slate-200">
                  <div className="text-slate-500">mAP@0.50</div>
                  <div className="text-lg font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                    {(research.localizationMetrics.mAP50 * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="p-3 rounded bg-slate-50 border border-slate-200">
                  <div className="text-slate-500">mAP@0.50:0.95</div>
                  <div className="text-lg font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                    {(research.localizationMetrics.mAP50_95 * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="p-3 rounded bg-slate-50 border border-slate-200">
                  <div className="text-slate-500">Mean IoU</div>
                  <div className="text-lg font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                    {research.localizationMetrics.meanIoU !== null
                      ? `${(research.localizationMetrics.meanIoU * 100).toFixed(2)}%`
                      : 'N/A'}
                  </div>
                </div>
                <div className="p-3 rounded bg-slate-50 border border-slate-200">
                  <div className="text-slate-500">Evaluated Images</div>
                  <div className="text-lg font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                    {research.localizationMetrics.evaluatedImages ?? '—'}
                  </div>
                </div>
              </div>
            </section>
          )}

          {/* Charts: Per-Condition Robustness + Confusion Matrix */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {research.conditionBreakdown.length > 0 && (
              <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                <h2 className="text-base font-semibold text-slate-900">
                  Standard Baseline vs Condition-Aware Accuracy by Image Condition
                </h2>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={research.conditionBreakdown.map((c) => ({
                        condition: c.condition,
                        Baseline: Number((c.standardModelAcc * 100).toFixed(1)),
                        ConditionAware: Number((c.conditionAwareAcc * 100).toFixed(1)),
                      }))}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis dataKey="condition" tick={{ fontSize: 10 }} interval={0} angle={-20} textAnchor="end" height={55} />
                      <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 12 }} />
                      <Bar dataKey="Baseline" fill="#94A3B8" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="ConditionAware" fill="#2563EB" radius={[3, 3, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>
            )}

            {firstConfusion && (
              <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                <h2 className="text-base font-semibold text-slate-900">
                  Confusion Matrix (Independent Test)
                </h2>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs font-mono tabular-nums border-collapse">
                    <thead>
                      <tr>
                        <th className="p-1.5 border border-slate-200 bg-slate-50 text-left">
                          True \ Pred
                        </th>
                        {firstConfusion.labels.map((lbl) => (
                          <th key={lbl} className="p-1.5 border border-slate-200 bg-slate-50">
                            {lbl}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {firstConfusion.matrix.map((row, rIdx) => (
                        <tr key={rIdx}>
                          <td className="p-1.5 border border-slate-200 bg-slate-50 font-medium">
                            {firstConfusion.labels[rIdx]}
                          </td>
                          {row.map((val, cIdx) => (
                            <td
                              key={cIdx}
                              className={`p-1.5 border border-slate-200 text-center ${
                                rIdx === cIdx ? 'bg-blue-50 font-semibold text-blue-900' : ''
                              }`}
                            >
                              {val}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}
          </div>
        </>
      )}
    </div>
  );
}
