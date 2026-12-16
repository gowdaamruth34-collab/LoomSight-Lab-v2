import { ArrowRight, Camera, CheckCircle2, Clock, AlertTriangle } from 'lucide-react';
import type { AppTab, DashboardStats } from '../types/inspection';

interface DashboardViewProps {
  stats: DashboardStats | null;
  loading: boolean;
  onNavigate: (tab: AppTab) => void;
  onOpenSession: (sessionId: string) => void;
  onStartNewInspection: () => void;
}

export function DashboardView({
  stats,
  loading,
  onNavigate,
  onOpenSession,
  onStartNewInspection,
}: DashboardViewProps) {
  if (loading && !stats) {
    return (
      <div className="space-y-6">
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          {Array.from({ length: 8 }).map((_, i) => (
            <div key={i} className="h-24 bg-white border border-slate-200 rounded-lg animate-pulse" />
          ))}
        </div>
      </div>
    );
  }

  const hasSessions = (stats?.totalSessions || 0) > 0;
  const loadedModelsCount = stats?.models.filter((m) => m.loaded).length || 0;
  const totalModelsCount = stats?.models.length || 3;

  const kpis = [
    {
      label: 'Total Inspection Sessions',
      value: stats ? String(stats.totalSessions) : '0',
      sub: hasSessions ? 'Persisted session logs' : 'Insufficient data',
    },
    {
      label: 'Fabric Sections Captured',
      value: stats ? String(stats.totalSections) : '0',
      sub: hasSessions ? 'Across webcam & uploads' : 'No captures recorded',
    },
    {
      label: 'Successfully Analyzed',
      value: stats ? String(stats.analyzedSections) : '0',
      sub: stats && stats.pendingSections > 0 ? `${stats.pendingSections} pending ONNX model` : 'Classified sections',
    },
    {
      label: 'No Defect Detected (Not Certified)',
      value: stats ? String(stats.noDefectDetectedSections) : '0',
      sub:
        stats && stats.analyzedSections > 0
          ? 'No validated normal class; not certified defect-free'
          : 'No inspection results yet',
    },
    {
      label: 'Sections with AI candidates (unverified)',
      value: stats ? String(stats.defectiveSections) : '0',
      sub:
        stats && stats.needsReviewSections > 0
          ? `${stats.needsReviewSections} flagged for review`
          : 'At least one localized model box',
    },
    {
      label: 'Localized Model Detections',
      value: stats ? String(stats.totalLocalizedDetections) : '0',
      sub: 'Box detections, not ground-truth confirmed',
    },
    {
      label: 'Most Frequent Defect',
      value: stats?.mostFrequentDefect ? stats.mostFrequentDefect.label : 'Insufficient data',
      sub: stats?.mostFrequentDefect
        ? `${stats.mostFrequentDefect.count} recorded occurrence(s)`
        : 'Requires analyzed defective samples',
    },
    {
      label: 'Average Processing Time',
      value: stats?.avgProcessingMs !== null && stats?.avgProcessingMs !== undefined ? `${stats.avgProcessingMs} ms` : 'Insufficient data',
      sub: stats?.avgProcessingMs !== null && stats?.avgProcessingMs !== undefined ? 'Measured server pipeline' : 'No sections processed yet',
    },
  ];

  return (
    <div className="space-y-8">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-slate-200 pb-5">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Inspection Overview
          </h1>
          <p className="mt-1 text-sm text-slate-600 max-w-2xl">
            Real-time metrics computed strictly from recorded textile inspection sessions and active ONNX model diagnostics.
          </p>
        </div>
        <div className="flex items-center gap-3 shrink-0">
          <button
            onClick={onStartNewInspection}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 transition-colors whitespace-nowrap"
          >
            <Camera className="w-4 h-4" />
            Start Inspection
          </button>
        </div>
      </div>

      {/* Measured KPI Grid */}
      <section aria-label="Inspection KPIs">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {kpis.map((item) => (
            <div
              key={item.label}
              className="bg-white border border-slate-200 rounded-lg p-4 flex flex-col justify-between"
            >
              <span className="text-xs font-medium text-slate-500">{item.label}</span>
              <div className="mt-2 text-2xl font-semibold font-mono tabular-nums text-slate-900 truncate">
                {item.value}
              </div>
              <span className="mt-1 text-xs text-slate-500">{item.sub}</span>
            </div>
          ))}
        </div>
      </section>

      {/* Two-Column Split: Model Readiness + Recent Inspection History */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Model Readiness */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">Model Readiness</h2>
              <p className="text-xs text-slate-500 mt-0.5 font-mono tabular-nums">
                {loadedModelsCount} of {totalModelsCount} ONNX components active
              </p>
            </div>
            <button
              onClick={() => onNavigate('models')}
              className="text-xs font-medium text-blue-600 hover:text-blue-700 inline-flex items-center gap-1 whitespace-nowrap"
            >
              Manage Models
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          <div className="divide-y divide-slate-100">
            {(stats?.models || []).map((m) => (
              <div key={m.id} className="py-3 first:pt-0 last:pb-0 flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-sm font-medium text-slate-900 truncate">{m.title}</div>
                  <div className="text-xs font-mono text-slate-500 mt-0.5 truncate">
                    {m.filename} · {m.architecture}
                  </div>
                </div>
                <div className="shrink-0">
                  {m.loaded ? (
                    <span className="inline-flex items-center gap-1 text-xs font-medium text-emerald-700 whitespace-nowrap">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      Active
                    </span>
                  ) : m.loadError ? (
                    <span className="inline-flex items-center gap-1 text-xs font-medium text-red-700 whitespace-nowrap">
                      <AlertTriangle className="w-3.5 h-3.5" />
                      Error
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 text-xs font-medium text-amber-700 whitespace-nowrap">
                      <Clock className="w-3.5 h-3.5" />
                      Pending
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Recent Inspection History */}
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">Recent Inspection History</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Stored sessions from persistent disk repository
              </p>
            </div>
            <button
              onClick={() => onNavigate('history')}
              className="text-xs font-medium text-blue-600 hover:text-blue-700 inline-flex items-center gap-1 whitespace-nowrap"
            >
              View All
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>

          {!hasSessions ? (
            <div className="py-10 text-center space-y-3">
              <p className="text-sm font-medium text-slate-800">
                Insufficient Data — No Inspection Sessions Recorded
              </p>
              <p className="text-xs text-slate-500 max-w-md mx-auto">
                Start a live webcam inspection or upload fabric images to populate inspection results and latency logs.
              </p>
              <button
                onClick={onStartNewInspection}
                className="px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors"
              >
                Begin First Inspection
              </button>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 font-medium">
                    <th className="py-2 pr-3">Session</th>
                    <th className="py-2 px-2 text-right">Sections</th>
                    <th className="py-2 px-2 text-right">No Defect (Uncertified)</th>
                    <th className="py-2 px-2 text-right">AI Candidates (Unverified)</th>
                    <th className="py-2 px-2 text-right">Avg Time</th>
                    <th className="py-2 pl-2 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {stats?.recentSessions.map((session) => (
                    <tr key={session.id} className="hover:bg-slate-50">
                      <td className="py-2.5 pr-3">
                        <div className="font-medium text-slate-900 truncate max-w-[200px]">
                          {session.title}
                        </div>
                        <div className="text-slate-500 font-mono text-[11px]">
                          {session.id} · {new Date(session.createdAt).toLocaleDateString()}
                        </div>
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-800">
                        {session.summary.totalSections}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums text-emerald-700">
                        {session.summary.noDefectDetectedSections ?? session.summary.normalSections}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums text-red-700">
                        {session.summary.defectiveSections}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-700">
                        {session.summary.avgProcessingMs !== null
                          ? `${session.summary.avgProcessingMs} ms`
                          : '—'}
                      </td>
                      <td className="py-2.5 pl-2 text-right">
                        <button
                          onClick={() => onOpenSession(session.id)}
                          className="text-blue-600 hover:text-blue-800 font-medium whitespace-nowrap"
                        >
                          Open
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
