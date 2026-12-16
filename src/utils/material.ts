import type { ClassProbability } from '../types/inspection';

export function formatExperimentalMaterialPrediction(
  prediction: string | null,
  confidence: number | null,
  probabilities?: readonly ClassProbability[]
): string {
  if (prediction === 'Unknown') {
    const top = probabilities?.[0];
    return top
      ? `Unknown (top visual category: ${top.label}, ${(top.probability * 100).toFixed(1)}% model confidence)`
      : 'Unknown';
  }
  if (!prediction) return 'Unknown';
  return confidence !== null
    ? `${prediction} (experimental, ${(confidence * 100).toFixed(1)}% model confidence)`
    : `${prediction} (experimental)`;
}
