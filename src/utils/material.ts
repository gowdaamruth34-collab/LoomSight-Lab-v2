import type { ClassProbability } from '../types/inspection';

export function normalizeMaterialCategoryLabel(label: string): string {
  const trimmed = label.trim();
  const normalized = trimmed.toLowerCase();
  if (normalized === 'cotton mixed') {
    return 'Cotton Mixed';
  }
  if (normalized === 'cotton') {
    return 'Cotton';
  }
  if (normalized === 'polyester') {
    return 'Polyester';
  }
  return trimmed;
}

export function getUserFacingMaterialLabel(
  prediction: string | null
): 'Cotton' | 'Polyester' | 'Unknown / Needs Review' {
  const normalized = prediction?.trim().toLowerCase();
  if (normalized === 'cotton') return 'Cotton';
  if (normalized === 'polyester') return 'Polyester';
  return 'Unknown / Needs Review';
}

export function formatExperimentalMaterialPrediction(
  prediction: string | null,
  confidence: number | null,
  probabilities?: readonly ClassProbability[]
): string {
  const userLabel = getUserFacingMaterialLabel(prediction);
  if (userLabel === 'Unknown / Needs Review') {
    const top = probabilities?.[0];
    if (top) {
      const topName = normalizeMaterialCategoryLabel(top.label);
      return `Unknown / Needs Review (top visual category: ${topName}, ${(top.probability * 100).toFixed(1)}% model confidence)`;
    }
    return 'Unknown / Needs Review';
  }
  return confidence !== null
    ? `${userLabel} (experimental, ${(confidence * 100).toFixed(1)}% model confidence)`
    : `${userLabel} (experimental)`;
}

