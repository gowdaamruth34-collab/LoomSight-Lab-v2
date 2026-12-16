import type { DefectBox } from '../types/inspection';

export const CORE_DEFECT_LABELS = ['oil_spot', 'hole', 'broken_end'] as const;

function canonicalDefectLabel(label: string): string | null {
  const normalized = label.trim().toLowerCase().replace(/[\s-]+/g, '_');
  return CORE_DEFECT_LABELS.find((label) => label === normalized) ?? null;
}

export function formatDefectDisplayName(label: string): string {
  const normalized = canonicalDefectLabel(label);
  if (normalized === 'oil_spot') return 'Oil Spot';
  if (normalized === 'hole') return 'Hole';
  if (normalized === 'broken_end') return 'Broken Thread';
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

  return `Possible ${formatDefectDisplayName(normalized)} — location not confirmed (${(confidence * 100).toFixed(1)}% classifier confidence).`;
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
