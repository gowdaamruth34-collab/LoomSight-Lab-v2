import type {
  ActualDefectGroundTruth,
  DefectBox,
  SectionRecord,
} from '../types/inspection';

export const CORE_DEFECT_LABELS = ['oil_spot', 'hole', 'broken_end'] as const;

function canonicalDefectLabel(label: string): string | null {
  const normalized = label.trim().toLowerCase().replace(/[\s-]+/g, '_');
  return CORE_DEFECT_LABELS.find((item) => item === normalized) ?? null;
}

export function formatDefectDisplayName(label: string): string {
  const normalized = canonicalDefectLabel(label);
  if (normalized === 'oil_spot') return 'Oil Spot';
  if (normalized === 'hole') return 'Hole';
  if (normalized === 'broken_end') return 'Broken Thread';
  const clean = label.trim().toLowerCase().replace(/[\s-]+/g, '_');
  if (clean === 'stain' || clean === 'stains') return 'Stain';
  return label;
}

export function getUnlocalizedClassifierMessage(
  category: string | null,
  confidence: number | null,
  boxes: readonly Pick<DefectBox, 'label'>[],
  confidenceThreshold = 0.65
): string | null {
  const normalized = category ? canonicalDefectLabel(category) : null;
  if (
    !normalized ||
    confidence === null ||
    confidence < confidenceThreshold ||
    boxes.some((box) => canonicalDefectLabel(box.label) === normalized)
  ) {
    return null;
  }

  return `Possible ${formatDefectDisplayName(normalized)} — Location Unconfirmed (${(confidence * 100).toFixed(1)}% classifier confidence).`;
}

export function countDefectsByLabel(
  boxes: readonly Pick<DefectBox, 'label'>[],
  includeZeroCounts = false
): Array<{ label: string; count: number }> {
  const counts = new Map<string, number>();
  if (includeZeroCounts) {
    for (const label of CORE_DEFECT_LABELS) counts.set(label, 0);
  }
  for (const box of boxes) {
    counts.set(box.label, (counts.get(box.label) || 0) + 1);
  }
  return [...counts.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([label, count]) => ({ label, count }));
}

export interface DefectBoxGeometryMetrics {
  topPct: number;
  leftPct: number;
  widthPct: number;
  heightPct: number;
  topPx: number | null;
  leftPx: number | null;
  widthPx: number | null;
  heightPx: number | null;
}

export function getDefectBoxGeometryMetrics(
  box: Pick<DefectBox, 'x' | 'y' | 'width' | 'height'>,
  resolution?: { width: number; height: number } | null
): DefectBoxGeometryMetrics {
  const topPct = Math.round(box.y * 100);
  const leftPct = Math.round(box.x * 100);
  const widthPct = Math.round(box.width * 100);
  const heightPct = Math.round(box.height * 100);
  const hasRes = Boolean(
    resolution &&
      Number.isFinite(resolution.width) &&
      Number.isFinite(resolution.height) &&
      resolution.width > 0 &&
      resolution.height > 0
  );

  return {
    topPct,
    leftPct,
    widthPct,
    heightPct,
    topPx: hasRes ? Math.round(box.y * resolution!.height) : null,
    leftPx: hasRes ? Math.round(box.x * resolution!.width) : null,
    widthPx: hasRes ? Math.max(1, Math.round(box.width * resolution!.width)) : null,
    heightPx: hasRes ? Math.max(1, Math.round(box.height * resolution!.height)) : null,
  };
}

export function formatDefectCoordinates(
  box: Pick<DefectBox, 'x' | 'y' | 'width' | 'height'>,
  resolution?: { width: number; height: number } | null
): string {
  const m = getDefectBoxGeometryMetrics(box, resolution);
  const base = `Top ${m.topPct}%, Left ${m.leftPct}% · Size ${m.widthPct}% × ${m.heightPct}%`;

  if (m.topPx !== null && m.leftPx !== null && m.widthPx !== null && m.heightPx !== null) {
    return `${base} (${m.topPx}px, ${m.leftPx}px · ${m.widthPx}×${m.heightPx}px)`;
  }

  return base;
}

export interface PerClassVerificationRow {
  category: Exclude<ActualDefectGroundTruth, 'unreviewed' | 'multiple'>;
  label: string;
  imagesTested: number;
  predictedBoxes: number;
  truePositives: number;
  falsePositives: number;
  missedDefects: number;
  unreviewedBoxes: number;
}

export function summarizePerClassVerification(
  sections: readonly Pick<SectionRecord, 'defectBoxes' | 'verification'>[]
): {
  rows: PerClassVerificationRow[];
  multipleDefectImages: number;
  unreviewedImages: number;
  totalPredictedBoxes: number;
  totalTruePositives: number;
  totalFalsePositives: number;
  totalMissedDefects: number;
} {
  const map = new Map<PerClassVerificationRow['category'], PerClassVerificationRow>([
    [
      'broken_end',
      {
        category: 'broken_end',
        label: 'Broken End (broken_end)',
        imagesTested: 0,
        predictedBoxes: 0,
        truePositives: 0,
        falsePositives: 0,
        missedDefects: 0,
        unreviewedBoxes: 0,
      },
    ],
    [
      'hole',
      {
        category: 'hole',
        label: 'Hole (hole)',
        imagesTested: 0,
        predictedBoxes: 0,
        truePositives: 0,
        falsePositives: 0,
        missedDefects: 0,
        unreviewedBoxes: 0,
      },
    ],
    [
      'oil_spot',
      {
        category: 'oil_spot',
        label: 'Oil Spot (oil_spot)',
        imagesTested: 0,
        predictedBoxes: 0,
        truePositives: 0,
        falsePositives: 0,
        missedDefects: 0,
        unreviewedBoxes: 0,
      },
    ],
    [
      'defect_free',
      {
        category: 'defect_free',
        label: 'Defect-Free Fabric',
        imagesTested: 0,
        predictedBoxes: 0,
        truePositives: 0,
        falsePositives: 0,
        missedDefects: 0,
        unreviewedBoxes: 0,
      },
    ],
  ]);

  let multipleDefectImages = 0;
  let unreviewedImages = 0;
  let totalPredictedBoxes = 0;
  let totalTruePositives = 0;
  let totalFalsePositives = 0;
  let totalMissedDefects = 0;

  for (const section of sections) {
    const boxes = section.defectBoxes || [];
    const gt = section.verification?.groundTruth || 'unreviewed';
    const verdicts = section.verification?.boxVerdicts || [];
    const missed = Math.max(0, section.verification?.missedDefects || 0);

    totalPredictedBoxes += boxes.length;
    totalMissedDefects += missed;

    let secTp = 0;
    let secFp = 0;
    let secUnreviewed = 0;

    boxes.forEach((_box, idx) => {
      const verdict = verdicts[idx] || 'unreviewed';
      if (verdict === 'match') secTp += 1;
      else if (verdict === 'false_positive') secFp += 1;
      else secUnreviewed += 1;
    });

    totalTruePositives += secTp;
    totalFalsePositives += secFp;

    if (gt === 'unreviewed') {
      unreviewedImages += 1;
      continue;
    }

    if (gt === 'multiple') {
      multipleDefectImages += 1;
      // Credit each box verdict to its predicted class row when image has multiple defect types
      boxes.forEach((box, idx) => {
        const cls = canonicalDefectLabel(box.label);
        if (!cls) return;
        const row = map.get(cls as PerClassVerificationRow['category']);
        if (!row) return;
        row.predictedBoxes += 1;
        const verdict = verdicts[idx] || 'unreviewed';
        if (verdict === 'match') row.truePositives += 1;
        else if (verdict === 'false_positive') row.falsePositives += 1;
        else row.unreviewedBoxes += 1;
      });
      continue;
    }

    const row = map.get(gt);
    if (!row) continue;
    row.imagesTested += 1;
    row.predictedBoxes += boxes.length;
    row.truePositives += secTp;
    row.falsePositives += secFp;
    row.unreviewedBoxes += secUnreviewed;
    row.missedDefects += gt === 'defect_free' ? 0 : missed;
  }

  return {
    rows: [...map.values()],
    multipleDefectImages,
    unreviewedImages,
    totalPredictedBoxes,
    totalTruePositives,
    totalFalsePositives,
    totalMissedDefects,
  };
}

export interface DefectCheckSummaryItem {
  label: (typeof CORE_DEFECT_LABELS)[number];
  displayName: string;
  localizedCount: number;
  classifierProbability: number | null;
  statusText: string;
  flagged: boolean;
}

export function summarizeDefectChecks(
  section: Pick<
    SectionRecord,
    'defectCategory' | 'confidence' | 'classProbabilities' | 'defectBoxes' | 'localizationMode' | 'status'
  >,
  confidenceThreshold = 0.65
): DefectCheckSummaryItem[] {
  const boxes = section.defectBoxes || [];
  const probs = section.classProbabilities || [];
  const normalizedTop = section.defectCategory ? canonicalDefectLabel(section.defectCategory) : null;
  const localizerMissing = section.localizationMode === 'pending' || section.status === 'Model Pending';

  return CORE_DEFECT_LABELS.map((label) => {
    const localizedCount = boxes.filter((b) => canonicalDefectLabel(b.label) === label).length;
    const probEntry = probs.find((p) => canonicalDefectLabel(p.label) === label);
    const prob =
      probEntry?.probability ??
      (normalizedTop === label ? section.confidence : null);

    let statusText: string;
    let flagged = false;
    if (localizedCount > 0) {
      statusText = `${localizedCount} localized candidate${localizedCount === 1 ? '' : 's'}`;
      flagged = true;
    } else if (
      normalizedTop === label &&
      section.confidence !== null &&
      section.confidence >= confidenceThreshold
    ) {
      statusText = `Possible (${(section.confidence * 100).toFixed(0)}%, location unconfirmed)`;
      flagged = true;
    } else if (prob !== null && prob >= 0.45 && localizerMissing) {
      statusText = `Low/moderate classifier cue (${(prob * 100).toFixed(0)}%)`;
    } else if (section.status === 'Model Pending') {
      statusText = 'Model pending';
    } else {
      statusText = 'None detected (not certified)';
    }

    return {
      label,
      displayName: formatDefectDisplayName(label),
      localizedCount,
      classifierProbability: prob,
      statusText,
      flagged,
    };
  });
}


