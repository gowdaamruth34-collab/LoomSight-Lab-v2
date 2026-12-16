import {
  AlertTriangle,
  Clock,
  Loader2,
} from 'lucide-react';
import type { SectionStatus } from '../types/inspection';

export function StatusLabel({
  status,
  defectBoxCount = 0,
}: {
  status: SectionStatus;
  defectBoxCount?: number;
}) {
  if (
    status === 'AI Candidate Detections (Not Verified)' ||
    status === 'Defect Detected' ||
    defectBoxCount > 0
  ) {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-amber-700 whitespace-normal">
        <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
        AI localization candidate(s) — visually verify
      </span>
    );
  }
  if (
    status === 'No Defect Detected (Not Certified)' ||
    status === 'Normal'
  ) {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-amber-700 whitespace-normal">
        <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
        No defect confidently detected. This image is not certified defect-free.
      </span>
    );
  }
  if (
    status === 'Inspection Inconclusive' ||
    status === 'Needs Review' ||
    status === 'Defective' ||
    status === 'Unsupported'
  ) {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-amber-700 whitespace-nowrap">
        <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
        {status === 'Unsupported'
          ? 'Unsupported inspection'
          : status === 'Defective'
            ? 'Unverified classifier flag'
            : 'Inspection inconclusive'}
      </span>
    );
  }
  if (status === 'Poor Image Quality') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-orange-700 whitespace-nowrap">
        <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
        Poor image quality
      </span>
    );
  }
  if (status === 'Processing') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-blue-700 whitespace-nowrap">
        <Loader2 className="w-3.5 h-3.5 shrink-0 animate-spin" />
        Processing
      </span>
    );
  }
  if (status === 'Model Pending') {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-medium text-amber-700 whitespace-nowrap">
        <Clock className="w-3.5 h-3.5 shrink-0" />
        Inspection inconclusive - model pending
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 text-xs font-medium text-red-700 whitespace-nowrap">
      <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
      Analysis Failed
    </span>
  );
}
