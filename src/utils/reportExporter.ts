import { jsPDF } from 'jspdf';
import type { InspectionSession, ModelMetadata, SectionStatus } from '../types/inspection';
import {
  countDefectsByLabel,
  formatDefectCoordinates,
  formatDefectDisplayName,
  getUnlocalizedClassifierMessage,
} from './defects';
import { formatExperimentalMaterialPrediction } from './material';

function truthfulSectionStatus(
  status: SectionStatus,
  defectBoxCount: number
): string {
  if (
    status === 'AI Candidate Detections (Not Verified)' ||
    status === 'Defect Detected' ||
    defectBoxCount > 0
  ) {
    return 'AI Candidate Detections (Not Verified)';
  }
  if (
    status === 'Normal' ||
    status === 'No Defect Detected (Not Certified)'
  ) {
    return 'No defect confidently detected. This image is not certified defect-free.';
  }
  if (status === 'Defective') {
    return 'Inspection Inconclusive';
  }
  if (status === 'Needs Review') return 'Inspection Inconclusive';
  return status;
}

function sessionForExport(session: InspectionSession) {
  const sections = session.sections.map((section) => {
    const {
      defectCategory,
      confidence,
      ...sectionFields
    } = section;
    return {
      ...sectionFields,
      classifierOutputCategory: defectCategory,
      classifierOutputScore: confidence,
      status: truthfulSectionStatus(section.status, section.defectBoxes.length),
    };
  });
  const noDefectDetectedSections = sections.filter(
    (section) =>
      section.status ===
      'No defect confidently detected. This image is not certified defect-free.'
  ).length;
  const defectiveSections = sections.filter(
    (section) => section.status === 'AI Candidate Detections (Not Verified)'
  ).length;
  const totalCandidateDetections = sections.reduce(
    (total, section) => total + section.defectBoxes.length,
    0
  );
  return {
    ...session,
    sections,
    summary: {
      ...session.summary,
      noDefectDetectedSections,
      normalSections: 0,
      defectiveSections: 0,
      candidateDetectionSections: defectiveSections,
      confirmedDefectSections: 0,
      totalLocalizedDetections: totalCandidateDetections,
      totalConfirmedDefects: 0,
    },
  };
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function downloadJsonReport(session: InspectionSession, models: ModelMetadata[]): void {
  const exportSession = sessionForExport(session);
  const {
    totalLocalizedDetections: localizedDetections,
    ...truthfulSummary
  } = exportSession.summary;
  const payload = {
    system: 'LoomSight Lab — Intelligent Textile Fabric Inspection System',
    exportedAt: new Date().toISOString(),
    materialClassificationNotice:
      'Material labels are experimental visual categories and do not verify fiber composition.',
    localizationConfidenceNotice:
      'Localization boxes are unverified model candidates. Confidence scores are model outputs, not independently measured accuracy.',
    modelsStatus: models.map((m) => ({
      filename: m.filename,
      architecture: m.architecture,
      integrationStatus: m.integrationStatus,
      supportedClasses: m.supportedClasses,
      classMapping: m.classMapping,
      fileStatus: m.fileStatus,
      loadStatus: m.loadStatus,
      structuralStatus: m.structuralStatus,
      realInferenceStatus: m.realInferenceStatus,
      accuracyStatus: m.accuracyStatus,
    })),
    session: {
      ...exportSession,
      summary: {
        ...truthfulSummary,
        defectiveSections: 0,
        confirmedDefectSections: 0,
        candidateDetectionSections:
          exportSession.summary.candidateDetectionSections,
        totalLocalizedDetections: localizedDetections,
      },
    },
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  triggerBlobDownload(blob, `${session.id}_inspection_report.json`);
}

function escapeCsvCell(val: unknown): string {
  const str = val === null || val === undefined ? '' : String(val);
  if (/[",\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function downloadCsvReport(session: InspectionSession): void {
  const headers = [
    'Session ID',
    'Section #',
    'Section ID',
    'Captured At',
    'Source',
    'Status',
    'Classifier Output Category',
    'Classifier Score (%)',
    'Unlocalized Classifier Suggestion',
    'Classifier Probabilities (Not Localization)',
    'Defect Boxes Count',
    'AI Candidate Counts by Class (Unverified)',
    'Localized Regions (AI candidates; confidence is not accuracy)',
    'Experimental Visual Fabric Category (Not Fiber Composition)',
    'Material Status',
    'Experimental Model Confidence (%)',
    'Image Condition',
    'Quality Severity',
    'Brightness',
    'Sharpness',
    'Noise Estimate',
    'Uniformity',
    'Shadow Region',
    'Optional Illumination Comparison Saved',
    'Enhancement Method',
    'Preprocessing (ms)',
    'Classification (ms)',
    'Localization (ms)',
    'Material (ms)',
    'Total Processing (ms)',
    'Upload Warning',
  ];

  const rows = session.sections.map((s) => [
    session.id,
    s.sectionIndex,
    s.id,
    s.capturedAt,
    s.source,
    truthfulSectionStatus(s.status, s.defectBoxes.length),
    s.defectCategory
      ? formatDefectDisplayName(s.defectCategory)
      : 'Pending',
    s.confidence !== null ? (s.confidence * 100).toFixed(2) : '',
    getUnlocalizedClassifierMessage(
      s.defectCategory,
      s.confidence,
      s.defectBoxes
    ) ?? '',
    s.classProbabilities
      .map(
        ({ label, probability }) =>
          `${formatDefectDisplayName(label)}: ${(probability * 100).toFixed(1)}%`
      )
      .join('; '),
    s.defectBoxes.length,
    countDefectsByLabel(s.defectBoxes, true)
      .map(({ label, count }) => `${formatDefectDisplayName(label)}: ${count}`)
      .join('; '),
    s.defectBoxes
      .map(
        (b, i) =>
          `AI candidate ${b.regionNumber || i + 1}: ${formatDefectDisplayName(b.label)} @ ${b.locationDescription || 'Region'} [${formatDefectCoordinates(b, s.qualityMetrics.resolution)}] (${(b.confidence * 100).toFixed(1)}% model confidence)`
      )
      .join('; '),
    formatExperimentalMaterialPrediction(
      s.materialPrediction,
      s.materialConfidence,
      s.materialProbabilities
    ),
    s.materialStatus ?? 'Model Pending',
    s.materialConfidence !== null ? (s.materialConfidence * 100).toFixed(2) : '',
    s.qualityMetrics.imageCondition,
    s.qualityMetrics.qualitySeverity,
    s.qualityMetrics.brightness,
    s.qualityMetrics.sharpness,
    s.qualityMetrics.noiseEstimate,
    s.qualityMetrics.lightingUniformity,
    s.qualityMetrics.shadowRegion ?? '',
    s.enhancementApplied ? 'Yes (comparison only; original used for inference)' : 'No',
    s.enhancementMethod ?? '',
    s.timings.preprocessingMs,
    s.timings.classificationMs ?? '',
    s.timings.localizationMs ?? '',
    s.timings.materialMs ?? '',
    s.timings.totalMs,
    s.uploadWarning ?? '',
  ]);

  const csv = [headers, ...rows]
    .map((row) => row.map(escapeCsvCell).join(','))
    .join('\n');

  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  triggerBlobDownload(blob, `${session.id}_inspection_report.csv`);
}

async function fetchImageDataUrl(url: string): Promise<string | null> {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    const blob = await res.blob();
    return await new Promise<string>((resolve) => {
      const reader = new FileReader();
      reader.onloadend = () => resolve(String(reader.result));
      reader.readAsDataURL(blob);
    });
  } catch {
    return null;
  }
}

export async function downloadPdfReport(
  session: InspectionSession,
  models: ModelMetadata[]
): Promise<void> {
  const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
  const pageWidth = doc.internal.pageSize.getWidth();
  const exportSummary = sessionForExport(session).summary;
  let y = 16;

  const ensureSpace = (neededMm: number) => {
    if (y + neededMm > 278) {
      doc.addPage();
      y = 16;
    }
  };

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(16);
  doc.text('LOOMSIGHT LAB — TEXTILE INSPECTION REPORT', 14, y);
  y += 6;

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9);
  doc.setTextColor(71, 85, 105);
  doc.text(
    'Research System: Lightweight Deep Learning Technique for Textile Fabric Defect Classification Under Varying Image Conditions',
    14,
    y
  );
  y += 8;

  doc.setDrawColor(203, 213, 225);
  doc.line(14, y, pageWidth - 14, y);
  y += 6;

  doc.setTextColor(15, 23, 42);
  doc.setFontSize(10);
  doc.text(`Session ID: ${session.id}`, 14, y);
  doc.text(`Date: ${new Date(session.createdAt).toLocaleString()}`, 110, y);
  y += 5;
  doc.text(`Title: ${session.title}`, 14, y);
  doc.text(`Duration: ${(session.durationMs / 1000).toFixed(1)} s`, 110, y);
  y += 8;

  // Summary Box
  doc.setFillColor(248, 250, 252);
  doc.rect(14, y, pageWidth - 28, 22, 'F');
  doc.setFont('helvetica', 'bold');
  doc.text('Inspection Summary', 18, y + 6);
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9);
  doc.text(
    `Captured: ${session.summary.totalSections}   Analyzed: ${session.summary.analyzedSections}   No defect confidently detected (not certified defect-free): ${exportSummary.noDefectDetectedSections}   Sections with unverified AI candidates: ${exportSummary.candidateDetectionSections}   Needs Review: ${session.summary.needsReviewSections}`,
    18,
    y + 12
  );
  doc.text(
    `Pending Models: ${session.summary.pendingSections}   Localized Model Detections: ${exportSummary.totalLocalizedDetections}   Avg Processing: ${session.summary.avgProcessingMs !== null ? `${session.summary.avgProcessingMs} ms` : 'N/A'}`,
    18,
    y + 18
  );
  y += 28;

  // Model Readiness Disclosure
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(10);
  doc.text('Model Component Status (Active vs Pending)', 14, y);
  y += 5;
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.5);
  for (const m of models) {
    ensureSpace(8);
    doc.text(
      `• ${m.filename} [${m.architecture}]: ${m.integrationStatus}; Accuracy: ${m.accuracyStatus}${m.supportedClasses.length > 0 ? ` — Classes: ${m.supportedClasses.join(', ')}` : ''}`,
      16,
      y
    );
    y += 4.5;
  }
  y += 4;

  // Per-section breakdown
  for (const sec of session.sections) {
    ensureSpace(58);
    doc.setDrawColor(226, 232, 240);
    doc.line(14, y, pageWidth - 14, y);
    y += 5;

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10);
    doc.text(
      `Section #${sec.sectionIndex} (${sec.id}) — Status: ${truthfulSectionStatus(sec.status, sec.defectBoxes.length)}`,
      14,
      y
    );
    y += 5;

    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.5);
    const confStr = sec.confidence !== null ? `${(sec.confidence * 100).toFixed(1)}%` : 'Pending';
    const matStr = formatExperimentalMaterialPrediction(
      sec.materialPrediction,
      sec.materialConfidence,
      sec.materialProbabilities
    );

    doc.text(
      `Classifier output (not a defect confirmation): ${sec.defectCategory ? formatDefectDisplayName(sec.defectCategory) : 'None'} (${confStr})   |   Material: ${matStr} [${sec.materialStatus || 'Model Pending'}; not verified fiber composition]`,
      14,
      y
    );
    y += 4.5;
    const classifierProbabilities = sec.classProbabilities
      .map(
        ({ label, probability }) =>
          `${formatDefectDisplayName(label)} ${(probability * 100).toFixed(1)}%`
      )
      .join(' · ');
    if (classifierProbabilities) {
      const wrappedProbabilities = doc.splitTextToSize(
        `Classifier probabilities (not localization): ${classifierProbabilities}`,
        pageWidth - 28
      );
      doc.text(wrappedProbabilities, 14, y);
      y += wrappedProbabilities.length * 4 + 0.5;
    }
    const unlocalizedMessage = getUnlocalizedClassifierMessage(
      sec.defectCategory,
      sec.confidence,
      sec.defectBoxes
    );
    if (unlocalizedMessage) {
      const wrappedMessage = doc.splitTextToSize(
        unlocalizedMessage,
        pageWidth - 28
      );
      doc.text(wrappedMessage, 14, y);
      y += wrappedMessage.length * 4 + 0.5;
    }
    doc.text(
      `Condition: ${sec.qualityMetrics.imageCondition} (${sec.qualityMetrics.qualitySeverity})   |   Uniformity: ${(sec.qualityMetrics.lightingUniformity * 100).toFixed(0)}%   |   Brightness: ${sec.qualityMetrics.brightness}   |   Sharpness: ${sec.qualityMetrics.sharpness}`,
      14,
      y
    );
    y += 4.5;
    doc.text(
      `Timings — Preproc: ${sec.timings.preprocessingMs}ms, Classify: ${sec.timings.classificationMs ?? 'N/A'}ms, Total: ${sec.timings.totalMs}ms   |   Optional Comparison: ${sec.enhancementApplied ? 'corrected copy saved; inference used original' : 'not saved'}`,
      14,
      y
    );
    y += 4.5;

    if (sec.defectBoxes.length > 0) {
      const classCounts = countDefectsByLabel(sec.defectBoxes, true)
        .map(({ label, count }) => `${formatDefectDisplayName(label)}: ${count}`)
        .join(', ');
      const boxSummary = sec.defectBoxes
        .map(
          (b, i) =>
            `AI candidate ${b.regionNumber || i + 1}: ${formatDefectDisplayName(b.label)} @ ${b.locationDescription || 'Region'} [${formatDefectCoordinates(b, sec.qualityMetrics.resolution)}] (${(b.confidence * 100).toFixed(1)}% model confidence)`
        )
        .join(' | ');
      const wrappedBoxes = doc.splitTextToSize(
        `Unverified localizations (confidence is not accuracy). Counts by class: ${classCounts}. ${boxSummary}`,
        pageWidth - 28
      );
      doc.text(wrappedBoxes, 14, y);
      y += wrappedBoxes.length * 4 + 1;
    }

    if (sec.uploadWarning) {
      doc.setTextColor(180, 83, 9);
      const wrappedWarning = doc.splitTextToSize(`Warning: ${sec.uploadWarning}`, pageWidth - 28);
      doc.text(wrappedWarning, 14, y);
      doc.setTextColor(15, 23, 42);
      y += wrappedWarning.length * 4 + 1;
    }

    const origDataUrl = await fetchImageDataUrl(sec.originalImageUrl);
    const enhDataUrl = sec.enhancedImageUrl
      ? await fetchImageDataUrl(sec.enhancedImageUrl)
      : null;
    const annDataUrl = sec.annotatedImageUrl
      ? await fetchImageDataUrl(sec.annotatedImageUrl)
      : null;

    const detectPdfImgFormat = (dataUrl: string): 'PNG' | 'JPEG' =>
      dataUrl.startsWith('data:image/png') ? 'PNG' : 'JPEG';

    if (origDataUrl) {
      let xCursor = 14;
      try {
        doc.addImage(origDataUrl, detectPdfImgFormat(origDataUrl), xCursor, y, 42, 32);
        xCursor += 46;
      } catch {
        // Skip unembeddable image without aborting remaining report sections
      }
      if (enhDataUrl) {
        try {
          doc.addImage(enhDataUrl, detectPdfImgFormat(enhDataUrl), xCursor, y, 42, 32);
          xCursor += 46;
        } catch {
          // ignore
        }
      }
      if (annDataUrl) {
        try {
          doc.addImage(annDataUrl, detectPdfImgFormat(annDataUrl), xCursor, y, 42, 32);
        } catch {
          // ignore
        }
      }
      y += 35;
    } else {
      y += 3;
    }
  }

  doc.save(`${session.id}_inspection_report.pdf`);
}
