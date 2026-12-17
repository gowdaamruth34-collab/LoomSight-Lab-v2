import { Download } from 'lucide-react';
import type { InspectionSession } from '../types/inspection';
import { countDefectsByLabel, formatDefectDisplayName } from '../utils/defects';
import { formatExperimentalMaterialPrediction } from '../utils/material';
import { StatusLabel } from './StatusLabel';

interface BatchSummaryCardProps {
  session: InspectionSession;
  onViewResults: () => void;
}

export function computeDominantBatchMaterial(
  sections: ReadonlyArray<Pick<InspectionSession['sections'][number], 'materialPrediction' | 'materialConfidence'>>
): { material: string; confidence: number | null } {
  const materialVotes = new Map<string, { count: number; confSum: number }>();
  for (const s of sections) {
    const label = s.materialPrediction || 'Unknown';
    if (s.materialConfidence !== null) {
      const prev = materialVotes.get(label) || { count: 0, confSum: 0 };
      materialVotes.set(label, {
        count: prev.count + 1,
        confSum: prev.confSum + s.materialConfidence,
      });
    }
  }

  const unknownStats = materialVotes.get('Unknown');
  const unknownCount = unknownStats?.count ?? 0;

  let bestSupportedLabel: string | null = null;
  let bestSupportedCount = 0;
  let bestSupportedTie = false;

  for (const [label, stats] of materialVotes.entries()) {
    if (label === 'Unknown') continue;
    if (stats.count > bestSupportedCount) {
      bestSupportedCount = stats.count;
      bestSupportedLabel = label;
      bestSupportedTie = false;
    } else if (stats.count === bestSupportedCount) {
      bestSupportedTie = true;
    }
  }

  if (
    bestSupportedLabel &&
    !bestSupportedTie &&
    bestSupportedCount > unknownCount
  ) {
    const stats = materialVotes.get(bestSupportedLabel)!;
    return {
      material: bestSupportedLabel,
      confidence: stats.confSum / stats.count,
    };
  }

  return {
    material: 'Unknown',
    confidence: unknownStats ? unknownStats.confSum / unknownStats.count : null,
  };
}

export function BatchSummaryCard({ session, onViewResults }: BatchSummaryCardProps) {
  if (session.sections.length === 0) return null;

  const allBoxes = session.sections.flatMap((s) => s.defectBoxes);
  const counts = countDefectsByLabel(allBoxes);
  const countMap = new Map(counts.map((c) => [c.label, c.count]));

  const { material: dominantMaterial, confidence: dominantConfidence } =
    computeDominantBatchMaterial(session.sections);

  const annotatedSections = session.sections.filter((s) => s.annotatedImageUrl);

  return (
    <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Consolidated Inspection Summary ({session.sections.length} Frame{session.sections.length === 1 ? '' : 's'} / Image{session.sections.length === 1 ? '' : 's'})
          </h2>
          <p className="text-xs text-slate-500">
            Combined results across live camera captures, uploaded images, and video frames in this session.
          </p>
        </div>

        <button
          onClick={onViewResults}
          className="px-3.5 py-2 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 transition-colors"
        >
          Open Full Report & Export
        </button>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
        <div className="p-3 rounded bg-slate-50 border border-slate-200">
          <div className="text-slate-500">Oil Spots</div>
          <div className="mt-1 text-xl font-mono font-semibold text-slate-900">
            {countMap.get('oil_spot') || 0}
          </div>
        </div>
        <div className="p-3 rounded bg-slate-50 border border-slate-200">
          <div className="text-slate-500">Holes</div>
          <div className="mt-1 text-xl font-mono font-semibold text-slate-900">
            {countMap.get('hole') || 0}
          </div>
        </div>
        <div className="p-3 rounded bg-slate-50 border border-slate-200">
          <div className="text-slate-500">Broken Threads</div>
          <div className="mt-1 text-xl font-mono font-semibold text-slate-900">
            {countMap.get('broken_end') || 0}
          </div>
        </div>
        <div className="p-3 rounded bg-slate-50 border border-slate-200">
          <div className="text-slate-500">Total Defect Boxes</div>
          <div className="mt-1 text-xl font-mono font-semibold text-slate-900">
            {allBoxes.length}
          </div>
        </div>
        <div className="p-3 rounded bg-slate-50 border border-slate-200">
          <div className="text-slate-500">Dominant Material & Cloth Color</div>
          <div className="mt-1 text-xs font-medium text-slate-900">
            {formatExperimentalMaterialPrediction(dominantMaterial, dominantConfidence)}
          </div>
          {(() => {
            const firstColor = session.sections.find((s) => s.qualityMetrics.fabricColor)?.qualityMetrics.fabricColor;
            if (!firstColor) return null;
            return (
              <div className="mt-1.5 flex items-center gap-1.5 text-[11px] text-slate-700">
                <span
                  className="w-3.5 h-3.5 rounded border border-slate-300 shrink-0"
                  style={{ backgroundColor: firstColor.hex }}
                />
                <span>
                  {firstColor.name} ({firstColor.hex})
                </span>
              </div>
            );
          })()}
        </div>
      </div>

      {annotatedSections.length > 0 && (
        <div className="space-y-2">
          <div className="text-xs font-semibold text-slate-800">
            Marked Defect Photos ({annotatedSections.length})
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {annotatedSections.map((sec) => (
              <div
                key={sec.id}
                className="border border-slate-200 rounded-lg overflow-hidden bg-slate-50 flex flex-col justify-between"
              >
                <div className="aspect-[4/3] bg-slate-950 relative">
                  <img
                    src={sec.annotatedImageUrl!}
                    alt={`Annotated section ${sec.sectionIndex}`}
                    className="w-full h-full object-contain"
                  />
                  <span className="absolute top-2 left-2 px-2 py-0.5 rounded bg-slate-950/85 text-white text-[10px] font-mono">
                    #{sec.sectionIndex}
                  </span>
                </div>
                <div className="p-2.5 space-y-1.5 text-xs">
                  <StatusLabel status={sec.status} defectBoxCount={sec.defectBoxes.length} />
                  <div className="text-[11px] text-slate-700 font-mono">
                    {countDefectsByLabel(sec.defectBoxes)
                      .map(({ label, count }) => `${formatDefectDisplayName(label)}: ${count}`)
                      .join(' · ')}
                  </div>
                  <a
                    href={sec.annotatedImageUrl!}
                    download={`${session.id}-section-${sec.sectionIndex}-annotated.png`}
                    className="inline-flex items-center gap-1 text-[11px] font-medium text-blue-700 hover:text-blue-900"
                  >
                    <Download className="w-3 h-3" />
                    Download annotated photo
                  </a>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
