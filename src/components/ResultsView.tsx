
import { useState } from 'react';
import {
  AlertTriangle,
  Check,
  Download,
  FileSpreadsheet,
  FileText,
  Printer,
  RefreshCw,
} from 'lucide-react';
import type {
  ActualDefectGroundTruth,
  BoxReviewVerdict,
  InspectionSession,
  ModelMetadata,
  SectionRecord,
  SectionVerification,
} from '../types/inspection';
import { apiFetch } from '../utils/api';
import {
  downloadCsvReport,
  downloadJsonReport,
  downloadPdfReport,
} from '../utils/reportExporter';
import { StatusLabel } from './StatusLabel';
import {
  countDefectsByLabel,
  formatDefectDisplayName,
  getDefectBoxGeometryMetrics,
  getUnlocalizedClassifierMessage,
  summarizePerClassVerification,
} from '../utils/defects';
import {
  formatExperimentalMaterialPrediction,
  normalizeMaterialCategoryLabel,
} from '../utils/material';

interface ResultsViewProps {
  session: InspectionSession | null;
  models: ModelMetadata[];
  onSessionUpdated: (session: InspectionSession) => void;
  onGoToInspect: () => void;
}

function buildDefaultVerification(section: SectionRecord): SectionVerification {
  const existing = section.verification;
  return {
    groundTruth: existing?.groundTruth || 'unreviewed',
    boxVerdicts: section.defectBoxes.map(
      (_box, idx) => existing?.boxVerdicts?.[idx] || 'unreviewed'
    ),
    missedDefects: existing?.missedDefects ?? 0,
    notes: existing?.notes ?? '',
    verifiedAt: existing?.verifiedAt ?? null,
  };
}

export function ResultsView({
  session,
  models,
  onSessionUpdated,
  onGoToInspect,
}: ResultsViewProps) {
  const [exportingPdf, setExportingPdf] = useState(false);
  const [reanalyzingId, setReanalyzingId] = useState<string | null>(null);
  const [reanalyzeError, setReanalyzeError] = useState<string | null>(null);
  const [savingVerificationId, setSavingVerificationId] = useState<string | null>(null);
  const [verificationDrafts, setVerificationDrafts] = useState<
    Record<string, SectionVerification>
  >({});

  if (!session) {
    return (
      <div className="bg-white border border-slate-200 rounded-lg p-12 text-center space-y-3">
        <h1 className="text-lg font-semibold text-slate-900">No Inspection Session Selected</h1>
        <p className="text-xs text-slate-500 max-w-md mx-auto">
          Capture fabric sections in the Inspect console or open a previous session from Inspection History to review full classification, localization, quality, and timing results.
        </p>
        <button
          onClick={onGoToInspect}
          className="px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700"
        >
          Go to Inspect Console
        </button>
      </div>
    );
  }

  const handleReanalyzeSection = async (sectionId: string) => {
    setReanalyzingId(sectionId);
    setReanalyzeError(null);
    try {
      const res = await apiFetch(`/api/sessions/${session.id}/sections/${sectionId}/reanalyze`, {
        method: 'POST',
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(
          data.error || data.message || `Reanalysis failed (HTTP ${res.status}).`
        );
      }
      if (!data.session) {
        throw new Error('The server returned an incomplete reanalysis response.');
      }
      onSessionUpdated(data.session as InspectionSession);
    } catch (err) {
      setReanalyzeError(
        err instanceof Error ? err.message : 'Reanalysis failed.'
      );
    } finally {
      setReanalyzingId(null);
    }
  };

  const handlePdf = async () => {
    setExportingPdf(true);
    try {
      await downloadPdfReport(session, models);
    } finally {
      setExportingPdf(false);
    }
  };

  const getDraft = (section: SectionRecord): SectionVerification =>
    verificationDrafts[section.id] || buildDefaultVerification(section);

  const updateDraft = (
    section: SectionRecord,
    updater: (prev: SectionVerification) => SectionVerification
  ) => {
    setVerificationDrafts((prev) => ({
      ...prev,
      [section.id]: updater(prev[section.id] || buildDefaultVerification(section)),
    }));
  };

  const handleSaveVerification = async (section: SectionRecord) => {
    const draft = getDraft(section);
    setSavingVerificationId(section.id);
    setReanalyzeError(null);
    try {
      const res = await apiFetch(
        `/api/sessions/${session.id}/sections/${section.id}/verification`,
        {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            groundTruth: draft.groundTruth,
            boxVerdicts: draft.boxVerdicts,
            missedDefects: draft.missedDefects,
            notes: draft.notes,
          }),
        }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok || !data.session) {
        throw new Error(data.error || `Failed to save verification (HTTP ${res.status}).`);
      }
      setVerificationDrafts((prev) => {
        const next = { ...prev };
        delete next[section.id];
        return next;
      });
      onSessionUpdated(data.session as InspectionSession);
    } catch (err) {
      setReanalyzeError(
        err instanceof Error ? err.message : 'Failed to save verification.'
      );
    } finally {
      setSavingVerificationId(null);
    }
  };

  const perClassSummary = summarizePerClassVerification(session.sections);

  return (
    <div className="space-y-6 print-only-full">
      {/* Header & Export Toolbar */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Inspection Results & Report
          </h1>
          <p className="text-xs text-slate-500 mt-1 font-mono">
            Session {session.id} · {new Date(session.createdAt).toLocaleString()} · Duration{' '}
            {(session.durationMs / 1000).toFixed(1)}s
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 no-print">
          <button
            onClick={() => void handlePdf()}
            disabled={exportingPdf}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 disabled:opacity-60 whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            {exportingPdf ? 'Building PDF...' : 'Download PDF'}
          </button>
          <button
            onClick={() => downloadCsvReport(session)}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 whitespace-nowrap"
          >
            <FileSpreadsheet className="w-3.5 h-3.5" />
            Download CSV
          </button>
          <button
            onClick={() => downloadJsonReport(session, models)}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 whitespace-nowrap"
          >
            <FileText className="w-3.5 h-3.5" />
            Download JSON
          </button>
          <button
            onClick={() => window.print()}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 whitespace-nowrap"
          >
            <Printer className="w-3.5 h-3.5" />
            Print Report
          </button>
        </div>
      </div>

      {reanalyzeError && (
        <div
          role="alert"
          className="p-3 rounded-lg bg-red-50 border border-red-200 text-xs text-red-900"
        >
          {reanalyzeError}
        </div>
      )}

      {/* Session Summary KPI Row */}
      <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-3">
        {[
          { label: 'Captured', val: session.summary.totalSections },
          { label: 'Analyzed', val: session.summary.analyzedSections },
          {
            label: 'No Defect Detected (Not Certified)',
            val: session.summary.noDefectDetectedSections ?? session.summary.normalSections,
          },
          { label: 'Sections with AI candidates (unverified)', val: session.summary.defectiveSections },
          { label: 'Needs Review', val: session.summary.needsReviewSections },
          { label: 'Model Pending', val: session.summary.pendingSections },
          {
            label: 'Avg Total Time',
            val:
              session.summary.avgProcessingMs !== null
                ? `${session.summary.avgProcessingMs} ms`
                : '—',
          },
        ].map((item) => (
          <div key={item.label} className="bg-white border border-slate-200 rounded-lg p-3">
            <div className="text-[11px] text-slate-500">{item.label}</div>
            <div className="mt-1 text-lg font-semibold font-mono tabular-nums text-slate-900">
              {item.val}
            </div>
          </div>
        ))}
      </div>

      {/* Model Readiness Disclosure */}
      <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-2">
        <div className="text-xs font-semibold text-slate-900">
          Model Component Disclosure (Real Outputs vs Pending Models)
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
          {models.map((m) => (
            <div key={m.id} className="p-2.5 rounded bg-slate-50 border border-slate-200">
              <div className="font-mono font-medium text-slate-900">{m.filename}</div>
              <div className="text-slate-600 mt-0.5">{m.integrationStatus}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Per-Class Real-Image Localization Verification Summary */}
      {session.sections.length > 0 && (
        <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-xs font-semibold text-slate-900">
                Per-Class Localization Verification Summary
              </h2>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Compare predicted boxes on the untouched original images against visible defects below to record true matches, false positives, and missed defects per class.
              </p>
            </div>
            <div className="text-[11px] font-mono text-slate-600">
              Unreviewed images: {perClassSummary.unreviewedImages}
              {perClassSummary.multipleDefectImages > 0
                ? ` · Multi-defect images: ${perClassSummary.multipleDefectImages}`
                : ''}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] text-slate-500">
                  <th className="py-1.5 pr-3 font-medium">Actual Image Category</th>
                  <th className="py-1.5 px-3 font-medium">Tested Images</th>
                  <th className="py-1.5 px-3 font-medium">Predicted Boxes</th>
                  <th className="py-1.5 px-3 font-medium">Matched Visible (TP)</th>
                  <th className="py-1.5 px-3 font-medium">False Positives (FP)</th>
                  <th className="py-1.5 px-3 font-medium">Missed Defects (FN)</th>
                  <th className="py-1.5 pl-3 font-medium">Unreviewed Boxes</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {perClassSummary.rows.map((row) => (
                  <tr key={row.category}>
                    <td className="py-2 pr-3 font-sans font-medium text-slate-900">
                      {row.label}
                    </td>
                    <td className="py-2 px-3 text-slate-800">{row.imagesTested}</td>
                    <td className="py-2 px-3 text-slate-800">{row.predictedBoxes}</td>
                    <td className="py-2 px-3 text-emerald-700">{row.truePositives}</td>
                    <td className="py-2 px-3 text-red-700">{row.falsePositives}</td>
                    <td className="py-2 px-3 text-amber-700">
                      {row.category === 'defect_free' ? '—' : row.missedDefects}
                    </td>
                    <td className="py-2 pl-3 text-slate-500">{row.unreviewedBoxes}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Per-Section Detailed Cards */}
      {session.sections.length === 0 ? (
        <div className="bg-white border border-slate-200 rounded-lg p-10 text-center space-y-3">
          <p className="text-sm font-medium text-slate-800">No sections captured in this session.</p>
          <button
            onClick={onGoToInspect}
            className="px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700"
          >
            Capture Fabric Sections
          </button>
        </div>
      ) : (
        <div className="space-y-4">
          {session.sections.map((sec) => {
            const draft = getDraft(sec);
            return (
            <article
              key={sec.id}
              className="bg-white border border-slate-200 rounded-lg p-5 space-y-4"
            >
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
                <div className="flex flex-wrap items-center gap-3">
                  <h2 className="text-base font-semibold text-slate-900">
                    Section {sec.sectionIndex}
                  </h2>
                  {sec.originalFilename && (
                    <span className="text-xs font-mono text-slate-700 bg-slate-100 px-2 py-0.5 rounded">
                      {sec.originalFilename}
                    </span>
                  )}
                  <span className="text-xs font-mono text-slate-500">
                    {sec.id} · {sec.source.toUpperCase()} ·{' '}
                    {new Date(sec.capturedAt).toLocaleTimeString()}
                  </span>
                  <StatusLabel status={sec.status} defectBoxCount={sec.defectBoxes.length} />
                </div>

                <button
                  onClick={() => void handleReanalyzeSection(sec.id)}
                  disabled={reanalyzingId === sec.id}
                  className="no-print inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 border border-slate-300 rounded-lg hover:bg-slate-50 disabled:opacity-50"
                >
                  <RefreshCw
                    className={`w-3.5 h-3.5 ${reanalyzingId === sec.id ? 'animate-spin' : ''}`}
                  />
                  Re-run Inference
                </button>
              </div>

              {sec.uploadWarning && (
                <div
                  className={`flex items-start gap-2 p-3 rounded border text-xs ${
                    sec.qualityMetrics.qualitySeverity === 'severe_failure'
                      ? 'bg-red-50 border-red-200 text-red-900'
                      : 'bg-amber-50 border-amber-200 text-amber-900'
                  }`}
                >
                  <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                  <div className="space-y-1">
                    <div>{sec.uploadWarning}</div>
                    {sec.enhancementNote && (
                      <div className="font-mono text-[11px] opacity-90">
                        {sec.enhancementApplied ? 'Optional Comparison: ' : 'Correction Evaluation: '}
                        {sec.enhancementNote}
                      </div>
                    )}
                  </div>
                </div>
              )}

              {sec.errorMessage && (
                <div className="flex items-start gap-2 p-2.5 rounded bg-red-50 border border-red-200 text-xs text-red-900">
                  <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span>{sec.errorMessage}</span>
                </div>
              )}

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
                {/* Original + Optional Enhanced + Localized Images */}
                <div
                  className={`lg:col-span-5 grid grid-cols-1 ${
                    sec.enhancedImageUrl ? 'sm:grid-cols-3' : 'sm:grid-cols-2'
                  } gap-3`}
                >
                  <div className="space-y-1">
                    <div className="text-[11px] font-medium text-slate-500">
                      Original Uploaded Image (unchanged)
                    </div>
                    <div className="aspect-[4/3] bg-slate-100 border border-slate-200 rounded overflow-hidden">
                      <img
                        src={sec.originalImageUrl}
                        alt={`Original section ${sec.sectionIndex}`}
                        className="w-full h-full object-contain"
                      />
                    </div>
                  </div>

                  {sec.enhancedImageUrl && (
                    <div className="space-y-1">
                      <div className="text-[11px] font-medium text-slate-500">
                        Illumination-Corrected
                      </div>
                      <div className="aspect-[4/3] bg-slate-100 border border-blue-200 rounded overflow-hidden">
                        <img
                          src={sec.enhancedImageUrl}
                          alt={`Illumination corrected section ${sec.sectionIndex}`}
                          className="w-full h-full object-contain"
                        />
                      </div>
                    </div>
                  )}

                  <div className="space-y-1">
                    <div className="text-[11px] font-medium text-slate-500">
                      {sec.visualInspection?.annotatedImageUrl && !sec.annotatedImageUrl
                        ? 'Visual AI Defect Markup (Circled)'
                        : 'Original Image with Localized Boxes'}
                    </div>
                    {sec.annotatedImageUrl || sec.visualInspection?.annotatedImageUrl ? (
                      <>
                        <div className="aspect-[4/3] bg-slate-100 border border-slate-200 rounded overflow-hidden">
                          <img
                            src={sec.annotatedImageUrl || sec.visualInspection!.annotatedImageUrl!}
                            alt={`Marked defects section ${sec.sectionIndex}`}
                            className="w-full h-full object-contain"
                          />
                        </div>
                        <a
                          href={sec.annotatedImageUrl || sec.visualInspection!.annotatedImageUrl!}
                          download={`${session.id}-section-${sec.sectionIndex}-marked.png`}
                          className="inline-flex items-center gap-1 text-[11px] font-medium text-blue-700 hover:text-blue-900"
                        >
                          <Download className="w-3 h-3" />
                          Download marked photo
                        </a>
                        {sec.visualInspection && (
                          <div className="text-[11px] text-slate-700 bg-blue-50/70 border border-blue-200 rounded p-2">
                            <span className="font-semibold">Visual AI:</span> {sec.visualInspection.summary}
                          </div>
                        )}
                      </>
                    ) : (
                      <div className="aspect-[4/3] bg-slate-50 border border-dashed border-slate-300 rounded flex flex-col items-center justify-center p-3 text-center">
                        <span className="text-xs font-medium text-slate-600">
                          {sec.defectBoxes.length > 0
                            ? `${sec.defectBoxes.length} localized box(es); preview unavailable`
                            : sec.status === 'No Defect Detected (Not Certified)' ||
                                sec.status === 'Normal' ||
                                sec.localizationMode === 'none'
                              ? 'No defect confidently detected. This image is not certified defect-free.'
                              : 'No localization result available'}
                        </span>
                        <span className="text-[11px] text-slate-400 mt-1">
                          {sec.modelSnapshot.localizer}
                        </span>
                      </div>
                    )}
                  </div>
                </div>

                {/* All 14 Required Inspection Fields */}
                <div className="lg:col-span-7 grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs">
                  <div className="p-2.5 rounded bg-slate-50 border border-slate-200/80">
                    <div className="text-[11px] text-slate-500">Classifier Output (Not Confirmation)</div>
                    <div className="mt-0.5 font-medium text-slate-900">
                      {sec.defectCategory
                        ? formatDefectDisplayName(sec.defectCategory)
                        : 'Model Pending'}
                    </div>
                  </div>
                  <div className="p-2.5 rounded bg-slate-50 border border-slate-200/80">
                    <div className="text-[11px] text-slate-500">Classifier Output Score</div>
                    <div className="mt-0.5 font-mono font-semibold tabular-nums text-slate-900">
                      {sec.confidence !== null ? `${(sec.confidence * 100).toFixed(2)}%` : 'Pending'}
                    </div>
                  </div>
                  <div className="p-2.5 rounded bg-slate-50 border border-slate-200/80">
                    <div className="text-[11px] text-slate-500">AI Localization (Unverified)</div>
                    <div className="mt-0.5 font-mono text-slate-800">
                      {sec.defectBoxes.length > 0
                        ? `${sec.defectBoxes.length} candidate box(es)`
                        : sec.status === 'No Defect Detected (Not Certified)' ||
                            sec.status === 'Normal'
                          ? 'No defect confidently detected. This image is not certified defect-free.'
                          : sec.status === 'Poor Image Quality'
                            ? 'Inspection blocked due to poor image quality.'
                            : 'No reliable localization result is available; inspection is inconclusive.'}
                    </div>
                    <div className="mt-1 text-[10px] text-slate-600">
                      Counts: {countDefectsByLabel(sec.defectBoxes, true)
                        .map(({ label, count }) => `${formatDefectDisplayName(label)} ${count}`)
                        .join(' · ')}
                    </div>
                    <div className="mt-1 text-[10px] text-slate-500">
                      Scores are model confidence, not verified accuracy.
                    </div>
                  </div>

                  <div className="p-2.5 rounded bg-slate-50 border border-slate-200/80">
                    <div className="text-[11px] text-slate-500">
                      Experimental Visual Fabric Category
                    </div>
                    <div className="mt-0.5 font-medium text-slate-900">
                      {formatExperimentalMaterialPrediction(
                        sec.materialPrediction,
                        sec.materialConfidence,
                        sec.materialProbabilities
                      )}
                    </div>
                    {sec.materialStatus && (
                      <div className="text-[10px] font-mono text-slate-500 mt-0.5">
                        Status: {sec.materialStatus}
                      </div>
                    )}
                    <div className="text-[10px] text-slate-500 mt-1">
                      Appearance-based model output; not verified fiber composition.
                    </div>
                  </div>
                  <div className="p-2.5 rounded bg-slate-50 border border-slate-200/80">
                    <div className="text-[11px] text-slate-500">Image Condition & Cloth Color</div>
                    <div className="mt-0.5 font-medium text-slate-900">
                      {sec.qualityMetrics.imageCondition}
                    </div>
                    {sec.qualityMetrics.fabricColor && (
                      <div className="mt-1 flex items-center gap-1.5 text-[11px] text-slate-700">
                        <span
                          className="w-3.5 h-3.5 rounded border border-slate-300 shrink-0"
                          style={{ backgroundColor: sec.qualityMetrics.fabricColor.hex }}
                        />
                        <span>
                          {sec.qualityMetrics.fabricColor.name} ({sec.qualityMetrics.fabricColor.hex})
                        </span>
                      </div>
                    )}
                  </div>
                  <div className="p-2.5 rounded bg-slate-50 border border-slate-200/80">
                    <div className="text-[11px] text-slate-500">Processing Status</div>
                    <div className="mt-0.5">
                      <StatusLabel status={sec.status} defectBoxCount={sec.defectBoxes.length} />
                    </div>
                  </div>

                  <div className="p-2.5 rounded bg-slate-50 border border-slate-200/80">
                    <div className="text-[11px] text-slate-500">Brightness</div>
                    <div className="mt-0.5 font-mono tabular-nums text-slate-900">
                      {sec.qualityMetrics.brightness} / 255
                    </div>
                  </div>
                  <div className="p-2.5 rounded bg-slate-50 border border-slate-200/80">
                    <div className="text-[11px] text-slate-500">Sharpness (Laplacian)</div>
                    <div className="mt-0.5 font-mono tabular-nums text-slate-900">
                      {sec.qualityMetrics.sharpness}
                    </div>
                  </div>
                  <div className="p-2.5 rounded bg-slate-50 border border-slate-200/80">
                    <div className="text-[11px] text-slate-500">Noise Estimate (σ)</div>
                    <div className="mt-0.5 font-mono tabular-nums text-slate-900">
                      {sec.qualityMetrics.noiseEstimate}
                    </div>
                  </div>

                  <div className="p-2.5 rounded bg-slate-50 border border-slate-200/80">
                    <div className="text-[11px] text-slate-500">Preprocessing Time</div>
                    <div className="mt-0.5 font-mono tabular-nums text-slate-900">
                      {sec.timings.preprocessingMs} ms
                    </div>
                  </div>
                  <div className="p-2.5 rounded bg-slate-50 border border-slate-200/80">
                    <div className="text-[11px] text-slate-500">Classification Inference</div>
                    <div className="mt-0.5 font-mono tabular-nums text-slate-900">
                      {sec.timings.classificationMs !== null
                        ? `${sec.timings.classificationMs} ms`
                        : 'Pending'}
                    </div>
                  </div>
                  <div className="p-2.5 rounded bg-slate-50 border border-slate-200/80">
                    <div className="text-[11px] text-slate-500">Total Processing Time</div>
                    <div className="mt-0.5 font-mono font-semibold tabular-nums text-slate-900">
                      {sec.timings.totalMs} ms
                    </div>
                  </div>
                </div>
              </div>

              <p className="text-[11px] text-slate-500">
                Defect and material inference use the original uploaded image. Illumination-corrected images are optional comparisons only; localization boxes are drawn on an original-image copy.
              </p>

              {/* Defect Classification Probability Distribution */}
              <div className="border-t border-slate-100 pt-3 space-y-3">
                <div>
                  <h3 className="text-xs font-semibold text-slate-900">
                    Defect Classifier Probabilities (not localized detections)
                  </h3>
                  <p className="text-[11px] text-slate-500 mt-0.5">
                    Classification scores do not confirm a defect or its location. Only the localized candidates below provide spatial outputs.
                  </p>
                </div>

                {getUnlocalizedClassifierMessage(
                  sec.defectCategory,
                  sec.confidence,
                  sec.defectBoxes
                ) && (
                  <div className="rounded border border-amber-200 bg-amber-50 px-3 py-2 text-xs font-medium text-amber-900">
                    {getUnlocalizedClassifierMessage(
                      sec.defectCategory,
                      sec.confidence,
                      sec.defectBoxes
                    )}
                  </div>
                )}

                {sec.classProbabilities.length > 0 ? (
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-x-6 gap-y-3">
                    {sec.classProbabilities.map((item, index) => {
                      const percentage = Math.max(
                        0,
                        Math.min(100, item.probability * 100)
                      );
                      const label = formatDefectDisplayName(item.label);

                      return (
                        <div key={`${item.label}-${index}`} className="space-y-1">
                          <div className="flex items-center justify-between gap-3 text-xs">
                            <span className="font-medium text-slate-700 truncate">
                              {label}
                            </span>
                            <span className="font-mono tabular-nums text-slate-900 shrink-0">
                              {percentage.toFixed(1)}%
                            </span>
                          </div>
                          <div
                            className="h-2 w-full rounded-full bg-slate-100 overflow-hidden"
                            role="progressbar"
                            aria-label={`${label} classifier probability`}
                            aria-valuemin={0}
                            aria-valuemax={100}
                            aria-valuenow={percentage}
                          >
                            <div
                              className="h-full rounded-full bg-amber-500 transition-all"
                              style={{ width: `${percentage}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <p className="text-xs text-slate-500">
                    Defect class probabilities are unavailable for this section.
                  </p>
                )}
              </div>

              {/* Material Classification Probability Distribution */}
              <div className="border-t border-slate-100 pt-3 space-y-3">
                <div>
                  <h3 className="text-xs font-semibold text-slate-900">
                    Experimental Material-Category Scores
                  </h3>
                  <p className="text-[11px] text-slate-500 mt-0.5">
                    Model scores for dataset categories; not verified fiber composition.
                  </p>
                </div>

                {Array.isArray(sec.materialProbabilities) &&
                sec.materialProbabilities.length > 0 ? (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-3">
                    {sec.materialProbabilities.slice(0, 7).map((item, index) => {
                      const percentage = Math.max(
                        0,
                        Math.min(100, item.probability * 100)
                      );
                      const normalizedLabel = normalizeMaterialCategoryLabel(item.label);
                      const displayLabel =
                        normalizedLabel === 'Cotton Mixed'
                          ? 'Cotton Mixed (mapped to Unknown / Needs Review)'
                          : normalizedLabel;

                      return (
                        <div key={`${item.label}-${index}`} className="space-y-1">
                          <div className="flex items-center justify-between gap-3 text-xs">
                            <span className="font-medium text-slate-700 truncate">
                              {displayLabel}
                            </span>
                            <span className="font-mono tabular-nums text-slate-900 shrink-0">
                              {percentage.toFixed(2)}%
                            </span>
                          </div>
                          <div
                            className="h-2 w-full rounded-full bg-slate-100 overflow-hidden"
                            role="progressbar"
                            aria-label={`${displayLabel} probability`}
                            aria-valuemin={0}
                            aria-valuemax={100}
                            aria-valuenow={percentage}
                          >
                            <div
                              className="h-full rounded-full bg-blue-600 transition-all"
                              style={{ width: `${percentage}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <p className="text-xs text-slate-500">
                    Material class probabilities are unavailable for this section.
                  </p>
                )}
              </div>

              {/* Detailed Localized Defect Regions List & Visual Verification */}
              <div className="border-t border-slate-100 pt-3 space-y-4">
                {sec.defectBoxes.length > 0 ? (
                  <div className="space-y-2">
                    <div className="text-xs font-semibold text-slate-900">
                      AI Candidate Localizations ({sec.defectBoxes.length}) — visually verify;{' '}
                      {sec.localizationMode === 'segmentation' ? 'segmentation mask + boxes' : 'bounding boxes'}
                    </div>
                    <div className="text-[10px] text-slate-600">
                      Confidence scores are model outputs; independent detection accuracy has not been verified.
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5 text-xs">
                      {sec.defectBoxes.map((box, idx) => {
                        const m = getDefectBoxGeometryMetrics(box, sec.qualityMetrics.resolution);
                        const verdict = draft.boxVerdicts[idx] || 'unreviewed';
                        return (
                          <div
                            key={idx}
                            className="p-2.5 rounded bg-red-50/60 border border-red-200 space-y-1.5"
                          >
                            <div className="font-semibold text-red-950">
                              #{box.regionNumber || idx + 1} · Class: {formatDefectDisplayName(box.label)} ({box.label})
                            </div>
                            <div className="text-[11px] font-mono tabular-nums text-red-800">
                              Confidence: {(box.confidence * 100).toFixed(1)}% · {box.locationDescription || 'Frame Region'}
                            </div>
                            <div className="text-[10px] font-mono tabular-nums text-slate-700 grid grid-cols-2 gap-x-2 gap-y-0.5">
                              <span>Top: {m.topPct}%{m.topPx !== null ? ` (${m.topPx}px)` : ''}</span>
                              <span>Left: {m.leftPct}%{m.leftPx !== null ? ` (${m.leftPx}px)` : ''}</span>
                              <span>Width: {m.widthPct}%{m.widthPx !== null ? ` (${m.widthPx}px)` : ''}</span>
                              <span>Height: {m.heightPct}%{m.heightPx !== null ? ` (${m.heightPx}px)` : ''}</span>
                            </div>
                            <label className="no-print block pt-1 border-t border-red-200/70 text-[10px] text-slate-700">
                              Visual box check
                              <select
                                value={verdict}
                                onChange={(event) => {
                                  const nextVerdict = event.target.value as BoxReviewVerdict;
                                  updateDraft(sec, (prev) => {
                                    const nextVerdicts = [...prev.boxVerdicts];
                                    nextVerdicts[idx] = nextVerdict;
                                    return { ...prev, boxVerdicts: nextVerdicts };
                                  });
                                }}
                                className="mt-0.5 block w-full rounded border border-slate-300 bg-white px-2 py-1 text-[11px]"
                              >
                                <option value="unreviewed">Unreviewed</option>
                                <option value="match">Matches Visible Defect (TP)</option>
                                <option value="false_positive">False Positive (FP)</option>
                              </select>
                            </label>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div className="text-xs text-slate-500">
                    {sec.modelSnapshot.localizer.includes('Pending')
                      ? 'Spatial Defect Localization: Pending — defect_localizer_finetuned.onnx is not loaded. Image-level classification models do not invent bounding boxes.'
                      : 'No defect confidently detected. This image is not certified defect-free.'}
                  </div>
                )}

                {/* Record visible defect ground truth, missed defects, and notes */}
                <div className="no-print p-3 rounded-lg bg-slate-50 border border-slate-200 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="text-xs font-semibold text-slate-900">
                      Record Visual Verification (False Positives, Missed Defects & Class Result)
                    </div>
                    {sec.verification?.verifiedAt && (
                      <span className="text-[10px] font-mono text-emerald-700">
                        Saved {new Date(sec.verification.verifiedAt).toLocaleTimeString()}
                      </span>
                    )}
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-4 gap-2.5 items-end text-xs">
                    <label className="text-slate-700">
                      Actual visible image class
                      <select
                        value={draft.groundTruth}
                        onChange={(event) =>
                          updateDraft(sec, (prev) => ({
                            ...prev,
                            groundTruth: event.target.value as ActualDefectGroundTruth,
                          }))
                        }
                        className="mt-1 block w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                      >
                        <option value="unreviewed">Not Reviewed</option>
                        <option value="broken_end">Broken End (broken_end)</option>
                        <option value="hole">Hole (hole)</option>
                        <option value="oil_spot">Oil Spot (oil_spot)</option>
                        <option value="multiple">Multiple Defects</option>
                        <option value="defect_free">Defect-Free Fabric</option>
                      </select>
                    </label>
                    <label className="text-slate-700">
                      Missed visible defects (FN)
                      <input
                        type="number"
                        min={0}
                        max={50}
                        value={draft.missedDefects}
                        onChange={(event) =>
                          updateDraft(sec, (prev) => ({
                            ...prev,
                            missedDefects: Math.max(0, Math.min(50, Math.floor(Number(event.target.value) || 0))),
                          }))
                        }
                        className="mt-1 block w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-mono"
                      />
                    </label>
                    <label className="text-slate-700">
                      Verification note (optional)
                      <input
                        type="text"
                        value={draft.notes}
                        onChange={(event) =>
                          updateDraft(sec, (prev) => ({ ...prev, notes: event.target.value }))
                        }
                        placeholder="e.g. Box matches hairline warp thread"
                        className="mt-1 block w-full rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                      />
                    </label>
                    <button
                      onClick={() => void handleSaveVerification(sec)}
                      disabled={savingVerificationId === sec.id}
                      className="inline-flex items-center justify-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 disabled:opacity-50"
                    >
                      <Check className="w-3.5 h-3.5" />
                      {savingVerificationId === sec.id ? 'Saving...' : 'Save Verification'}
                    </button>
                  </div>
                </div>
              </div>
            </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
