import fs from 'fs';
import path from 'path';
import type {
  CalibrationSettings,
  InspectionSession,
  SectionRecord,
  SessionSummary,
} from '../src/types/inspection.ts';

const ROOT_DIR = process.cwd();
const configuredDataDir = process.env.LOOMSIGHT_DATA_DIR?.trim();
export const DATA_DIR = path.resolve(ROOT_DIR, configuredDataDir || 'data');
export const UPLOADS_DIR = path.resolve(DATA_DIR, 'uploads');
export const MODELS_DIR = path.resolve(ROOT_DIR, 'models');
const SESSIONS_FILE = path.resolve(DATA_DIR, 'sessions.json');
const SETTINGS_FILE = path.resolve(DATA_DIR, 'settings.json');

export const DEFAULT_CALIBRATION_SETTINGS: CalibrationSettings = {
  brightnessMin: 55,
  brightnessMax: 215,
  brightnessSevereMin: 28,
  brightnessSevereMax: 238,
  sharpnessMin: 65,
  sharpnessSevereMin: 28,
  blurMax: 62,
  noiseMax: 22,
  noiseSevereMax: 34,
  uniformityMin: 0.62,
  uniformitySevereMin: 0.36,
  coverageMin: 0.45,
  centerOffsetMax: 0.28,
  motionMax: 14,
  skinMax: 0.14,
  minResolutionWidth: 480,
  minResolutionHeight: 360,
  stableDurationMs: 1200,
  confidenceThreshold: 0.65,
  duplicateHammingThreshold: 6,
  autoCaptureEnabled: true,
  voiceGuidanceEnabled: true,
  voiceCooldownMs: 3200,
  allowIlluminationCorrection: true,
};

export function ensureDirectories(): void {
  for (const dir of [DATA_DIR, UPLOADS_DIR, MODELS_DIR]) {
    if (!fs.existsSync(dir)) {
      fs.mkdirSync(dir, { recursive: true });
    }
  }
}

export function resolveSafePath(baseDir: string, filename: string): string {
  const sanitized = path.basename(filename);
  const resolved = path.resolve(baseDir, sanitized);
  if (!resolved.startsWith(baseDir + path.sep)) {
    throw new Error('Invalid file path access rejected.');
  }
  return resolved;
}

export function computeSessionSummary(sections: SectionRecord[]): SessionSummary {
  const defectBreakdown: Record<string, number> = {};
  let analyzedSections = 0;
  let noDefectDetectedSections = 0;
  let normalSections = 0;
  let defectiveSections = 0;
  let needsReviewSections = 0;
  let pendingSections = 0;
  let failedSections = 0;
  let totalLocalizedDetections = 0;
  let processingSum = 0;
  let processingCount = 0;

  for (const s of sections) {
    if (s.status === 'Defect Detected' || s.defectBoxes.length > 0) {
      analyzedSections++;
      defectiveSections++;
      totalLocalizedDetections += s.defectBoxes.length;
      for (const box of s.defectBoxes) {
        defectBreakdown[box.label] = (defectBreakdown[box.label] || 0) + 1;
      }
    } else if (
      s.status === 'No Defect Detected (Not Certified)' ||
      s.status === 'Normal'
    ) {
      analyzedSections++;
      noDefectDetectedSections++;
      needsReviewSections++;
    } else if (
      s.status === 'Inspection Inconclusive' ||
      s.status === 'Poor Image Quality' ||
      s.status === 'Unsupported' ||
      s.status === 'Needs Review' ||
      s.status === 'Defective'
    ) {
      analyzedSections++;
      needsReviewSections++;
    } else if (s.status === 'Model Pending') {
      pendingSections++;
    } else if (s.status === 'Analysis Failed') {
      failedSections++;
    }

    if (typeof s.timings?.totalMs === 'number' && s.timings.totalMs > 0) {
      processingSum += s.timings.totalMs;
      processingCount++;
    }
  }

  return {
    totalSections: sections.length,
    analyzedSections,
    noDefectDetectedSections,
    normalSections,
    defectiveSections,
    needsReviewSections,
    pendingSections,
    failedSections,
    totalLocalizedDetections,
    totalConfirmedDefects: totalLocalizedDetections,
    defectBreakdown,
    avgProcessingMs: processingCount > 0 ? Number((processingSum / processingCount).toFixed(2)) : null,
  };
}

function readJsonSafe<T>(filePath: string, fallback: T): T {
  ensureDirectories();
  if (!fs.existsSync(filePath)) {
    return fallback;
  }
  try {
    const raw = fs.readFileSync(filePath, 'utf-8');
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function writeJsonAtomic(filePath: string, data: unknown): void {
  ensureDirectories();
  const tempPath = `${filePath}.${Date.now()}.tmp`;
  fs.writeFileSync(tempPath, JSON.stringify(data, null, 2), 'utf-8');
  fs.renameSync(tempPath, filePath);
}

export function loadSettings(): CalibrationSettings {
  const saved = readJsonSafe<Partial<CalibrationSettings>>(SETTINGS_FILE, {});
  return { ...DEFAULT_CALIBRATION_SETTINGS, ...saved };
}

export function saveSettings(next: Partial<CalibrationSettings>): CalibrationSettings {
  const merged = { ...loadSettings(), ...next };
  writeJsonAtomic(SETTINGS_FILE, merged);
  return merged;
}

export function loadSessions(): InspectionSession[] {
  const sessions = readJsonSafe<InspectionSession[]>(SESSIONS_FILE, []);
  return sessions.map((session) => ({
    ...session,
    summary: computeSessionSummary(session.sections || []),
  }));
}

export function saveSessions(sessions: InspectionSession[]): void {
  const normalized = sessions.map((session) => ({
    ...session,
    summary: computeSessionSummary(session.sections || []),
  }));
  writeJsonAtomic(SESSIONS_FILE, normalized);
}

export function getSessionById(id: string): InspectionSession | undefined {
  return loadSessions().find((s) => s.id === id);
}

export function upsertSession(session: InspectionSession): InspectionSession {
  const sessions = loadSessions();
  const updated: InspectionSession = {
    ...session,
    updatedAt: new Date().toISOString(),
    summary: computeSessionSummary(session.sections),
  };
  const idx = sessions.findIndex((s) => s.id === updated.id);
  if (idx >= 0) {
    sessions[idx] = updated;
  } else {
    sessions.unshift(updated);
  }
  saveSessions(sessions);
  return updated;
}

export function extractUploadFilename(url: string | null | undefined): string | null {
  if (!url || !url.startsWith('/api/uploads/')) return null;
  const withoutQuery = url.split('?')[0];
  const filename = withoutQuery.replace('/api/uploads/', '').trim();
  return filename.length > 0 ? filename : null;
}

export function deleteSessionById(id: string): boolean {
  const sessions = loadSessions();
  const target = sessions.find((s) => s.id === id);
  if (!target) return false;

  for (const sec of target.sections) {
    for (const url of [
      sec.originalImageUrl,
      sec.enhancedImageUrl,
      sec.annotatedImageUrl,
      sec.visualInspection?.annotatedImageUrl,
    ]) {
      const fname = extractUploadFilename(url);
      if (fname) {
        try {
          const full = resolveSafePath(UPLOADS_DIR, fname);
          if (fs.existsSync(full)) fs.unlinkSync(full);
        } catch {
          // ignore cleanup errors
        }
      }
    }
  }

  saveSessions(sessions.filter((s) => s.id !== id));
  return true;
}
