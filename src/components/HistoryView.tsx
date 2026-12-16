import { useState } from 'react';
import { Download, Search, Trash2, Eye } from 'lucide-react';
import type { InspectionSession, ModelMetadata } from '../types/inspection';
import { downloadCsvReport, downloadJsonReport, downloadPdfReport } from '../utils/reportExporter';
import { formatDefectDisplayName } from '../utils/defects';

interface HistoryViewProps {
  sessions: InspectionSession[];
  models: ModelMetadata[];
  onOpenSession: (sessionId: string) => void;
  onDeleteSession: (sessionId: string) => Promise<void>;
}

export function HistoryView({
  sessions,
  models,
  onOpenSession,
  onDeleteSession,
}: HistoryViewProps) {
  const [query, setQuery] = useState('');
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [compareSessionId, setCompareSessionId] = useState<string | null>(null);

  const filtered = sessions.filter((s) => {
    if (!query.trim()) return true;
    const q = query.toLowerCase();
    return s.id.toLowerCase().includes(q) || s.title.toLowerCase().includes(q);
  });

  const comparedSession = sessions.find((s) => s.id === compareSessionId) || null;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Inspection History
          </h1>
          <p className="text-xs text-slate-600 mt-1">
            Persistent archive of inspection sessions, captured fabric sections, and exportable reports.
          </p>
        </div>

        <div className="relative w-full sm:w-64">
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search session ID or title..."
            className="w-full pl-8 pr-3 py-2 text-xs bg-white border border-slate-300 rounded-lg focus:outline-none focus:border-blue-600"
          />
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="bg-white border border-slate-200 rounded-lg p-12 text-center">
          <p className="text-sm font-medium text-slate-800">
            {sessions.length === 0
              ? 'No inspection sessions saved yet.'
              : 'No sessions match your search query.'}
          </p>
        </div>
      ) : (
        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-500 font-medium">
                  <th className="py-2.5 px-4">Session</th>
                  <th className="py-2.5 px-3">Date & Time</th>
                  <th className="py-2.5 px-3 text-right">Sections</th>
                  <th className="py-2.5 px-3 text-right">No Defect (Uncertified)</th>
                  <th className="py-2.5 px-3 text-right">AI Candidates (Unverified)</th>
                  <th className="py-2.5 px-3 text-right">Review</th>
                  <th className="py-2.5 px-3 text-right">Avg Time</th>
                  <th className="py-2.5 px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filtered.map((s) => (
                  <tr key={s.id} className="hover:bg-slate-50">
                    <td className="py-3 px-4">
                      <div className="font-medium text-slate-900">{s.title}</div>
                      <div className="text-[11px] font-mono text-slate-500">{s.id}</div>
                    </td>
                    <td className="py-3 px-3 text-slate-600 font-mono text-[11px]">
                      {new Date(s.createdAt).toLocaleString()}
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums">
                      {s.summary.totalSections}
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-emerald-700">
                      {s.summary.noDefectDetectedSections ?? s.summary.normalSections}
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-red-700">
                      {s.summary.defectiveSections}
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums text-amber-700">
                      {s.summary.needsReviewSections}
                    </td>
                    <td className="py-3 px-3 text-right font-mono tabular-nums">
                      {s.summary.avgProcessingMs !== null ? `${s.summary.avgProcessingMs} ms` : '—'}
                    </td>
                    <td className="py-3 px-4 text-right">
                      <div className="inline-flex items-center gap-2">
                        <button
                          onClick={() => onOpenSession(s.id)}
                          className="inline-flex items-center gap-1 text-blue-600 hover:text-blue-800 font-medium"
                        >
                          <Eye className="w-3.5 h-3.5" />
                          Report
                        </button>
                        {s.sections.length >= 2 && (
                          <button
                            onClick={() =>
                              setCompareSessionId(compareSessionId === s.id ? null : s.id)
                            }
                            className="text-slate-600 hover:text-slate-900 font-medium"
                          >
                            Compare
                          </button>
                        )}
                        <button
                          onClick={() => void downloadPdfReport(s, models)}
                          title="Download PDF"
                          className="text-slate-600 hover:text-slate-900"
                        >
                          <Download className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={() => downloadCsvReport(s)}
                          className="text-slate-600 hover:text-slate-900 font-mono text-[11px]"
                        >
                          CSV
                        </button>
                        <button
                          onClick={() => downloadJsonReport(s, models)}
                          className="text-slate-600 hover:text-slate-900 font-mono text-[11px]"
                        >
                          JSON
                        </button>
                        {confirmDeleteId === s.id ? (
                          <span className="inline-flex items-center gap-1 ml-1">
                            <button
                              onClick={async () => {
                                await onDeleteSession(s.id);
                                setConfirmDeleteId(null);
                              }}
                              className="text-red-700 font-semibold"
                            >
                              Confirm
                            </button>
                            <button
                              onClick={() => setConfirmDeleteId(null)}
                              className="text-slate-500"
                            >
                              Cancel
                            </button>
                          </span>
                        ) : (
                          <button
                            onClick={() => setConfirmDeleteId(s.id)}
                            aria-label={`Delete session ${s.id}`}
                            className="text-red-600 hover:text-red-800 ml-1"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Side-by-side Section Comparison Drawer */}
      {comparedSession && (
        <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <h2 className="text-sm font-semibold text-slate-900">
              Section Comparison — {comparedSession.title} ({comparedSession.sections.length} sections)
            </h2>
            <button
              onClick={() => setCompareSessionId(null)}
              className="text-xs text-slate-500 hover:text-slate-900"
            >
              Close Comparison
            </button>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {comparedSession.sections.map((sec) => (
              <div key={sec.id} className="border border-slate-200 rounded p-3 space-y-2 text-xs">
                <div className="aspect-[4/3] bg-slate-100 rounded overflow-hidden">
                  <img
                    src={sec.annotatedImageUrl || sec.originalImageUrl}
                    alt={`Section ${sec.sectionIndex}`}
                    className="w-full h-full object-cover"
                  />
                </div>
                <div className="font-semibold text-slate-900">
                  Section {sec.sectionIndex} · {sec.status}
                </div>
                <div className="font-mono text-[11px] text-slate-600 space-y-0.5">
                  <div>Condition: {sec.qualityMetrics.imageCondition}</div>
                  <div>Brightness: {sec.qualityMetrics.brightness}</div>
                  <div>Sharpness: {sec.qualityMetrics.sharpness}</div>
                  <div>Noise: {sec.qualityMetrics.noiseEstimate}</div>
                  <div>
                    Defect: {sec.defectCategory
                      ? formatDefectDisplayName(sec.defectCategory)
                      : 'Pending'}
                    {sec.confidence !== null ? ` (${(sec.confidence * 100).toFixed(1)}%)` : ''}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
