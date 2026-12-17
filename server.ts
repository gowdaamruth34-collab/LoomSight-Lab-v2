import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import multer from 'multer';
import os from 'os';
import path from 'path';
import crypto from 'crypto';
import type {
  ActualDefectGroundTruth,
  BoxReviewVerdict,
  CalibrationSettings,
  DashboardStats,
  ExperimentResultsPayload,
  InspectionSession,
  ModelSlotId,
  SectionRecord,
  SectionVerification,
} from './src/types/inspection.ts';
import {
  createPreviewDataUrl,
  hammingDistanceHex,
  validateImageMagicBytes,
} from './server/imageAnalyzer.ts';
import {
  benchmarkLoadedModel,
  initializeModels,
  listUnregisteredModels,
  releaseLoadedModelSessions,
  runSectionInference,
  validateDirectLocalizerFiles,
  validateModelCandidateFiles,
  verifyModelInference,
  verifyModelCandidateInference,
} from './server/onnxEngine.ts';
import { runVisualDefectInspection } from './server/geminiInspector.ts';
// TEMPORARY DIRECT LOCALIZER UPLOADER — safe to remove after Phase 2 verification
import {
  DIRECT_CHUNK_MAX_BYTES,
  DirectUploadHttpError,
  MAX_LOCALIZER_ONNX_BYTES,
  abortDirectLocalizerChunkSession,
  appendDirectLocalizerChunk,
  commitDirectLocalizerChunkSession,
  getDirectLocalizerDiskStatus,
  initDirectLocalizerChunkSession,
  processDirectLocalizerUpload,
  verifyConfiguredAdminToken,
} from './server/directLocalizerUpload.ts';
import {
  DEFAULT_CALIBRATION_SETTINGS,
  MODELS_DIR,
  UPLOADS_DIR,
  deleteSessionById,
  ensureDirectories,
  extractUploadFilename,
  getSessionById,
  loadSessions,
  loadSettings,
  resolveSafePath,
  saveSettings,
  upsertSession,
} from './server/storage.ts';

const PORT = Number(process.env.PORT) || 3000;
const HOST = process.env.HOST?.trim() || '0.0.0.0';
const MODEL_CANDIDATES_DIR = path.resolve(MODELS_DIR, '.candidates');
const MODEL_IDS: ModelSlotId[] = [
  'defect_classifier_cond',
  'defect_localizer',
  'material_classifier',
];

interface ModelCandidateManifest {
  id: string;
  modelId: ModelSlotId;
  createdAt: string;
  structuralStatus: 'Verified' | 'Failed';
  accuracyStatus: 'Not Independently Evaluated' | 'Independently Evaluated';
  structure?: Awaited<ReturnType<typeof validateModelCandidateFiles>>;
  realInferenceStatus: 'Not Tested' | 'Succeeded' | 'Failed';
  lastInferenceAt: string | null;
  lastInference?: {
    predictionSummary: string;
    latencyMs: number;
    inputShape: number[];
    outputShapes: Record<string, number[]>;
    inputLayout: string;
  };
  lastError: string | null;
  promotedAt: string | null;
}

function isModelSlotId(value: unknown): value is ModelSlotId {
  return typeof value === 'string' && MODEL_IDS.includes(value as ModelSlotId);
}

function isCandidateId(value: string): boolean {
  return /^[a-f0-9]{32}$/.test(value);
}

function candidateDirectory(modelId: ModelSlotId, candidateId: string): string {
  if (!isCandidateId(candidateId)) throw new Error('Invalid candidate ID.');
  return path.join(MODEL_CANDIDATES_DIR, modelId, candidateId);
}

function readCandidateManifest(
  modelId: ModelSlotId,
  candidateId: string
): ModelCandidateManifest {
  const manifestPath = path.join(
    candidateDirectory(modelId, candidateId),
    'candidate.json'
  );
  const manifest = JSON.parse(
    fs.readFileSync(manifestPath, 'utf-8')
  ) as ModelCandidateManifest;
  if (manifest.id !== candidateId || manifest.modelId !== modelId) {
    throw new Error('Candidate manifest identity does not match its directory.');
  }
  return manifest;
}

function writeCandidateManifest(manifest: ModelCandidateManifest): void {
  const dir = candidateDirectory(manifest.modelId, manifest.id);
  const tempPath = path.join(dir, 'candidate.json.tmp');
  fs.writeFileSync(tempPath, JSON.stringify(manifest, null, 2), 'utf-8');
  fs.renameSync(tempPath, path.join(dir, 'candidate.json'));
}

function requireModelAdmin(
  req: express.Request,
  res: express.Response,
  next: express.NextFunction
): void {
  const configuredToken = process.env.LOOMSIGHT_MODEL_ADMIN_TOKEN;
  if (configuredToken) {
    const bearer = req.get('authorization') || '';
    const providedToken = bearer.startsWith('Bearer ')
      ? bearer.slice('Bearer '.length)
      : '';
    const expected = Buffer.from(configuredToken);
    const provided = Buffer.from(providedToken);
    if (
      expected.length > 0 &&
      expected.length === provided.length &&
      crypto.timingSafeEqual(expected, provided)
    ) {
      next();
      return;
    }
    res.status(403).json({ error: 'Model administration authorization required.' });
    return;
  }

  const remoteAddress = req.socket.remoteAddress || '';
  const address = remoteAddress.startsWith('::ffff:')
    ? remoteAddress.slice('::ffff:'.length)
    : remoteAddress;
  if (address === '127.0.0.1' || address === '::1') {
    next();
    return;
  }
  res.status(403).json({
    error: 'Model administration is limited to loopback unless LOOMSIGHT_MODEL_ADMIN_TOKEN is configured.',
  });
}

ensureDirectories();

const imageUpload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024 },
});

const modelUpload = multer({
  storage: multer.diskStorage({
    destination: (_req, _file, cb) => cb(null, os.tmpdir()),
    filename: (_req, file, cb) => {
      const safe = `${Date.now()}_${path.basename(file.originalname)}`;
      cb(null, safe);
    },
  }),
  limits: { fileSize: 120 * 1024 * 1024 },
});

// TEMPORARY DIRECT LOCALIZER UPLOADER — safe to remove after Phase 2 verification
const directLocalizerUpload = multer({
  storage: multer.diskStorage({
    destination: (_req, _file, cb) => cb(null, os.tmpdir()),
    filename: (_req, file, cb) => {
      const safe = `direct_loc_${Date.now()}_${crypto.randomBytes(4).toString('hex')}_${path.basename(file.originalname)}`;
      cb(null, safe);
    },
  }),
  limits: { fileSize: MAX_LOCALIZER_ONNX_BYTES, files: 4 },
});

const directLocalizerChunkUpload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: DIRECT_CHUNK_MAX_BYTES, files: 1 },
});

function requireDirectLocalizerAdminToken(
  req: express.Request,
  res: express.Response,
  next: express.NextFunction
): void {
  const auth = verifyConfiguredAdminToken(
    process.env.LOOMSIGHT_MODEL_ADMIN_TOKEN,
    req.get('authorization')
  );
  if (!auth.ok) {
    res.status(auth.status).json({ error: auth.error, code: auth.code });
    return;
  }
  next();
}

function sanitizeText(val: unknown, maxLen = 240): string {
  if (typeof val !== 'string') return '';
  return val.trim().slice(0, maxLen);
}

function validateSettingsPatch(body: Record<string, unknown>): Partial<CalibrationSettings> {
  const numFields: Array<[keyof CalibrationSettings, number, number]> = [
    ['brightnessMin', 5, 180],
    ['brightnessMax', 100, 254],
    ['brightnessSevereMin', 1, 140],
    ['brightnessSevereMax', 150, 255],
    ['sharpnessMin', 5, 500],
    ['sharpnessSevereMin', 1, 300],
    ['blurMax', 5, 100],
    ['noiseMax', 1, 80],
    ['noiseSevereMax', 5, 100],
    ['uniformityMin', 0.1, 0.99],
    ['uniformitySevereMin', 0.05, 0.9],
    ['coverageMin', 0.1, 0.95],
    ['centerOffsetMax', 0.05, 0.8],
    ['motionMax', 1, 60],
    ['skinMax', 0.01, 0.8],
    ['minResolutionWidth', 160, 3840],
    ['minResolutionHeight', 120, 2160],
    ['stableDurationMs', 300, 5000],
    ['confidenceThreshold', 0.3, 0.99],
    ['duplicateHammingThreshold', 0, 24],
    ['voiceCooldownMs', 1000, 15000],
  ];

  const out: Partial<CalibrationSettings> = {};
  for (const [key, min, max] of numFields) {
    if (key in body) {
      const v = Number(body[key]);
      if (!Number.isFinite(v) || v < min || v > max) {
        throw new Error(`Invalid setting "${key}": must be between ${min} and ${max}.`);
      }
      (out as Record<string, number>)[key] = v;
    }
  }
  if ('autoCaptureEnabled' in body) {
    out.autoCaptureEnabled = Boolean(body.autoCaptureEnabled);
  }
  if ('voiceGuidanceEnabled' in body) {
    out.voiceGuidanceEnabled = Boolean(body.voiceGuidanceEnabled);
  }
  if ('allowIlluminationCorrection' in body) {
    out.allowIlluminationCorrection = Boolean(body.allowIlluminationCorrection);
  }
  return out;
}

function scanDatasetFolders(): {
  defects: string[];
  localization: string[];
  material: string[];
} {
  const datasetsRoot = path.resolve(process.cwd(), 'datasets');
  const readSub = (sub: string) => {
    const dir = path.resolve(datasetsRoot, sub);
    if (!fs.existsSync(dir)) return [];
    return fs
      .readdirSync(dir, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => d.name);
  };
  return {
    defects: readSub('defects'),
    localization: readSub('localization'),
    material: readSub('material'),
  };
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '4mb' }));

  // Warm up and cache ONNX sessions once on server startup
  await initializeModels(false);

  app.get('/api/health', async (_req, res) => {
    const models = await initializeModels(false);
    const mem = process.memoryUsage();
    res.json({
      ok: true,
      uptimeSeconds: Math.round(process.uptime()),
      memoryRssMb: Number((mem.rss / (1024 * 1024)).toFixed(1)),
      loadedModels: models.filter((m) => m.loaded).map((m) => m.filename),
    });
  });

  app.get('/api/dashboard', async (_req, res) => {
    const sessions = loadSessions();
    const models = await initializeModels(false);

    let totalSections = 0;
    let analyzedSections = 0;
    let noDefectDetectedSections = 0;
    let normalSections = 0;
    let defectiveSections = 0;
    let needsReviewSections = 0;
    let pendingSections = 0;
    let failedSections = 0;
    let totalLocalizedDetections = 0;
    const defectFreq: Record<string, number> = {};
    let processingSum = 0;
    let processingCount = 0;

    for (const session of sessions) {
      totalSections += session.summary.totalSections;
      analyzedSections += session.summary.analyzedSections;
      noDefectDetectedSections += session.summary.noDefectDetectedSections;
      normalSections += session.summary.normalSections;
      defectiveSections += session.summary.defectiveSections;
      needsReviewSections += session.summary.needsReviewSections;
      pendingSections += session.summary.pendingSections;
      failedSections += session.summary.failedSections;
      totalLocalizedDetections += session.summary.totalLocalizedDetections;

      for (const [label, count] of Object.entries(session.summary.defectBreakdown)) {
        defectFreq[label] = (defectFreq[label] || 0) + count;
      }
      for (const sec of session.sections) {
        if (typeof sec.timings?.totalMs === 'number' && sec.timings.totalMs > 0) {
          processingSum += sec.timings.totalMs;
          processingCount++;
        }
      }
    }

    let mostFrequentDefect: { label: string; count: number } | null = null;
    for (const [label, count] of Object.entries(defectFreq)) {
      if (!mostFrequentDefect || count > mostFrequentDefect.count) {
        mostFrequentDefect = { label, count };
      }
    }

    const payload: DashboardStats = {
      totalSessions: sessions.length,
      totalSections,
      analyzedSections,
      noDefectDetectedSections,
      normalSections,
      defectiveSections,
      needsReviewSections,
      pendingSections,
      failedSections,
      totalLocalizedDetections,
      totalConfirmedDefects: totalLocalizedDetections,
      mostFrequentDefect,
      avgProcessingMs:
        processingCount > 0 ? Number((processingSum / processingCount).toFixed(2)) : null,
      models,
      recentSessions: sessions.slice(0, 8),
    };

    res.json(payload);
  });

  app.get('/api/models', async (_req, res) => {
    const models = await initializeModels(false);
    const unregisteredFiles = listUnregisteredModels();
    res.json({ models, unregisteredFiles });
  });

  app.post('/api/models/reload', requireModelAdmin, async (_req, res) => {
    const models = await initializeModels(true);
    const unregisteredFiles = listUnregisteredModels();
    res.json({ models, unregisteredFiles });
  });

  // TEMPORARY DIRECT LOCALIZER UPLOADER — safe to remove after Phase 2 verification
  app.get('/api/models/direct-localizer-status', (_req, res) => {
    res.json(getDirectLocalizerDiskStatus(MODELS_DIR));
  });

  app.post(
    '/api/models/direct-localizer-upload',
    requireDirectLocalizerAdminToken,
    directLocalizerUpload.array('files', 4),
    async (req, res) => {
      const uploaded = (req.files as Express.Multer.File[] | undefined) || [];
      try {
        const confirmOverwrite =
          typeof req.body?.confirmOverwrite === 'string'
            ? req.body.confirmOverwrite
            : undefined;
        const declaredOnnxSize =
          req.body?.declaredOnnxSize !== undefined
            ? Number(req.body.declaredOnnxSize)
            : null;
        const declaredMetaSize =
          req.body?.declaredMetaSize !== undefined
            ? Number(req.body.declaredMetaSize)
            : null;

        const result = await processDirectLocalizerUpload({
          files: uploaded.map((f) => ({
            originalname: f.originalname,
            path: f.path,
            size: f.size,
          })),
          modelsDir: MODELS_DIR,
          confirmOverwrite,
          declaredOnnxSize,
          declaredMetaSize,
          validatePair: validateDirectLocalizerFiles,
          beforeActivate: releaseLoadedModelSessions,
          afterActivate: () => initializeModels(true),
        });

        res.status(200).json({
          ...result,
          diskStatus: getDirectLocalizerDiskStatus(MODELS_DIR),
          unregisteredFiles: listUnregisteredModels(),
        });
      } catch (err) {
        if (err instanceof DirectUploadHttpError) {
          res.status(err.status).json({
            error: err.message,
            code: err.code,
            ...(err.details || {}),
          });
          return;
        }
        res.status(400).json({
          error: err instanceof Error ? err.message : 'Direct localizer upload failed.',
          code: 'DIRECT_UPLOAD_FAILED',
        });
      } finally {
        for (const f of uploaded) {
          if (f.path && fs.existsSync(f.path)) {
            try {
              fs.unlinkSync(f.path);
            } catch {
              // ignore temp cleanup failure
            }
          }
        }
      }
    }
  );

  app.post(
    '/api/models/direct-localizer-upload/init',
    requireDirectLocalizerAdminToken,
    (req, res) => {
      try {
        const result = initDirectLocalizerChunkSession({
          onnxFilename: typeof req.body?.onnxFilename === 'string' ? req.body.onnxFilename : '',
          metaFilename: typeof req.body?.metaFilename === 'string' ? req.body.metaFilename : '',
          onnxSize: Number(req.body?.onnxSize),
          metaSize: Number(req.body?.metaSize),
          confirmOverwrite:
            typeof req.body?.confirmOverwrite === 'string' ? req.body.confirmOverwrite : undefined,
          modelsDir: MODELS_DIR,
        });
        res.status(200).json({ ok: true, ...result });
      } catch (err) {
        if (err instanceof DirectUploadHttpError) {
          res.status(err.status).json({
            error: err.message,
            code: err.code,
            ...(err.details || {}),
          });
          return;
        }
        res.status(400).json({
          error: err instanceof Error ? err.message : 'Failed to initialize direct localizer upload.',
          code: 'DIRECT_UPLOAD_INIT_FAILED',
        });
      }
    }
  );

  app.post(
    '/api/models/direct-localizer-upload/chunk',
    requireDirectLocalizerAdminToken,
    directLocalizerChunkUpload.single('chunk'),
    (req, res) => {
      try {
        const uploadId = typeof req.body?.uploadId === 'string' ? req.body.uploadId : '';
        const kind = req.body?.kind === 'meta' ? 'meta' : 'onnx';
        const chunkIndex = Number(req.body?.chunkIndex);
        const file = req.file;
        if (!file) {
          throw new DirectUploadHttpError(400, 'INCOMPLETE_UPLOAD', 'No chunk payload received.');
        }
        const status = appendDirectLocalizerChunk({
          uploadId,
          kind,
          chunkIndex,
          buffer: file.buffer,
        });
        res.status(200).json({ ok: true, ...status });
      } catch (err) {
        if (err instanceof DirectUploadHttpError) {
          res.status(err.status).json({
            error: err.message,
            code: err.code,
            ...(err.details || {}),
          });
          return;
        }
        res.status(400).json({
          error: err instanceof Error ? err.message : 'Chunk upload failed.',
          code: 'DIRECT_UPLOAD_CHUNK_FAILED',
        });
      }
    }
  );

  app.post(
    '/api/models/direct-localizer-upload/commit',
    requireDirectLocalizerAdminToken,
    async (req, res) => {
      try {
        const uploadId = typeof req.body?.uploadId === 'string' ? req.body.uploadId : '';
        const confirmOverwrite =
          typeof req.body?.confirmOverwrite === 'string' ? req.body.confirmOverwrite : undefined;
        const result = await commitDirectLocalizerChunkSession({
          uploadId,
          confirmOverwrite,
          validatePair: validateDirectLocalizerFiles,
          beforeActivate: releaseLoadedModelSessions,
          afterActivate: () => initializeModels(true),
        });
        res.status(200).json({
          ...result,
          diskStatus: getDirectLocalizerDiskStatus(MODELS_DIR),
          unregisteredFiles: listUnregisteredModels(),
        });
      } catch (err) {
        if (err instanceof DirectUploadHttpError) {
          res.status(err.status).json({
            error: err.message,
            code: err.code,
            ...(err.details || {}),
          });
          return;
        }
        res.status(400).json({
          error: err instanceof Error ? err.message : 'Direct localizer commit failed.',
          code: 'DIRECT_UPLOAD_COMMIT_FAILED',
        });
      }
    }
  );

  app.post(
    '/api/models/direct-localizer-upload/abort',
    requireDirectLocalizerAdminToken,
    (req, res) => {
      const uploadId = typeof req.body?.uploadId === 'string' ? req.body.uploadId : '';
      abortDirectLocalizerChunkSession(uploadId);
      res.status(200).json({ ok: true });
    }
  );

  app.get('/api/models/candidates', requireModelAdmin, (_req, res) => {
    const candidates: ModelCandidateManifest[] = [];
    for (const modelId of MODEL_IDS) {
      const modelDir = path.join(MODEL_CANDIDATES_DIR, modelId);
      if (!fs.existsSync(modelDir)) continue;
      for (const entry of fs.readdirSync(modelDir, { withFileTypes: true })) {
        if (!entry.isDirectory() || !isCandidateId(entry.name)) continue;
        candidates.push(readCandidateManifest(modelId, entry.name));
      }
    }
    res.json({ candidates });
  });

  app.post(
    '/api/models/upload',
    requireModelAdmin,
    modelUpload.fields([
      { name: 'onnx', maxCount: 1 },
      { name: 'metadata', maxCount: 1 },
    ]),
    async (req, res) => {
      const files = req.files as Record<string, Express.Multer.File[]> | undefined;
      const uploaded = [...(files?.onnx || []), ...(files?.metadata || [])];
      try {
        const modelId = req.body?.modelId;
        const onnxFile = files?.onnx?.[0];
        const metadataFile = files?.metadata?.[0];
        if (!isModelSlotId(modelId)) {
          res.status(400).json({ error: 'A valid modelId is required.' });
          return;
        }
        if (!onnxFile || !metadataFile) {
          res.status(400).json({
            error: 'Upload both an ONNX file and its matching JSON metadata sidecar.',
          });
          return;
        }
        if (
          path.extname(onnxFile.originalname).toLowerCase() !== '.onnx' ||
          path.extname(metadataFile.originalname).toLowerCase() !== '.json'
        ) {
          res.status(400).json({ error: 'Candidate files must be .onnx and .json.' });
          return;
        }

        const structure = await validateModelCandidateFiles(
          modelId,
          onnxFile.path,
          metadataFile.path
        );
        const candidateId = crypto.randomBytes(16).toString('hex');
        const dir = candidateDirectory(modelId, candidateId);
        fs.mkdirSync(dir, { recursive: true });
        fs.copyFileSync(onnxFile.path, path.join(dir, 'model.onnx'));
        fs.copyFileSync(metadataFile.path, path.join(dir, 'metadata.json'));
        const manifest: ModelCandidateManifest = {
          id: candidateId,
          modelId,
          createdAt: new Date().toISOString(),
          structuralStatus: 'Verified',
          accuracyStatus: 'Not Independently Evaluated',
          structure,
          realInferenceStatus: 'Not Tested',
          lastInferenceAt: null,
          lastError: null,
          promotedAt: null,
        };
        writeCandidateManifest(manifest);
        res.status(201).json({
          ok: true,
          candidate: manifest,
          accuracyStatus: 'Not Independently Evaluated',
        });
      } catch (err) {
        res.status(400).json({
          error: err instanceof Error ? err.message : 'Candidate validation failed.',
        });
      } finally {
        for (const file of uploaded) {
          if (fs.existsSync(file.path)) fs.unlinkSync(file.path);
        }
      }
    }
  );

  app.post(
    '/api/models/candidates/:modelId/:candidateId/verify',
    requireModelAdmin,
    imageUpload.single('image'),
    async (req, res) => {
      const { modelId, candidateId } = req.params;
      const file = req.file;
      if (!isModelSlotId(modelId) || !isCandidateId(candidateId)) {
        res.status(400).json({ error: 'Invalid model or candidate ID.' });
        return;
      }
      if (!file || !validateImageMagicBytes(file.buffer)) {
        res.status(400).json({ error: 'Upload a valid real image sample for inference.' });
        return;
      }
      try {
        const manifest = readCandidateManifest(modelId, candidateId);
        const dir = candidateDirectory(modelId, candidateId);
        try {
          const result = await verifyModelCandidateInference(
            modelId,
            path.join(dir, 'model.onnx'),
            path.join(dir, 'metadata.json'),
            file.buffer
          );
          manifest.realInferenceStatus = 'Succeeded';
          manifest.lastInferenceAt = new Date().toISOString();
          manifest.lastInference = result;
          manifest.lastError = null;
          writeCandidateManifest(manifest);
          res.json({
            ok: true,
            verificationType: 'real_image_sample',
            accuracyStatus: 'Not Independently Evaluated',
            candidate: manifest,
            ...result,
          });
        } catch (err) {
          manifest.realInferenceStatus = 'Failed';
          manifest.lastInferenceAt = new Date().toISOString();
          manifest.lastError = err instanceof Error
            ? err.message
            : 'Candidate sample inference failed.';
          writeCandidateManifest(manifest);
          throw err;
        }
      } catch (err) {
        res.status(400).json({
          error: err instanceof Error ? err.message : 'Candidate sample inference failed.',
        });
      }
    }
  );

  app.post(
    '/api/models/candidates/:modelId/:candidateId/promote',
    requireModelAdmin,
    async (req, res) => {
      const { modelId, candidateId } = req.params;
      if (!isModelSlotId(modelId) || !isCandidateId(candidateId)) {
        res.status(400).json({ error: 'Invalid model or candidate ID.' });
        return;
      }
      if (req.body?.confirmation !== 'PROMOTE') {
        res.status(400).json({ error: 'Explicit PROMOTE confirmation is required.' });
        return;
      }

      let activeModelPath: string | null = null;
      let activeMetadataPath: string | null = null;
      let backupModelPath: string | null = null;
      let backupMetadataPath: string | null = null;
      let tempModelPath: string | null = null;
      let tempMetadataPath: string | null = null;
      let hadActiveModel = false;
      let hadActiveMetadata = false;
      let promotionStarted = false;

      try {
        const manifest = readCandidateManifest(modelId, candidateId);
        if (
          manifest.structuralStatus !== 'Verified' ||
          manifest.realInferenceStatus !== 'Succeeded'
        ) {
          res.status(409).json({
            error: 'Candidate must pass structural checks and real-image sample inference before promotion.',
          });
          return;
        }
        if (manifest.accuracyStatus !== 'Independently Evaluated') {
          res.status(409).json({
            error: 'Candidate promotion is blocked until independent evaluation status is recorded. A single-image inference is not an accuracy evaluation.',
          });
          return;
        }

        const activeMetadata = (await initializeModels(false)).find((model) => model.id === modelId);
        if (!activeMetadata) throw new Error('Registered model slot was not found.');
        activeModelPath = resolveSafePath(MODELS_DIR, activeMetadata.filename);
        const metadataFilename = activeMetadata.filename.replace(/\.onnx$/i, '.meta.json');
        activeMetadataPath = resolveSafePath(MODELS_DIR, metadataFilename);
        const dir = candidateDirectory(modelId, candidateId);
        const candidateModelPath = path.join(dir, 'model.onnx');
        const candidateMetadataPath = path.join(dir, 'metadata.json');
        const backupDir = path.join(
          MODEL_CANDIDATES_DIR,
          'backups',
          `${new Date().toISOString().replace(/[:.]/g, '-')}-${candidateId}`,
          modelId
        );
        fs.mkdirSync(backupDir, { recursive: true });
        hadActiveModel = fs.existsSync(activeModelPath);
        hadActiveMetadata = fs.existsSync(activeMetadataPath);
        backupModelPath = path.join(backupDir, 'previous.onnx');
        backupMetadataPath = path.join(backupDir, 'previous.meta.json');
        if (hadActiveModel) fs.copyFileSync(activeModelPath, backupModelPath);
        if (hadActiveMetadata) fs.copyFileSync(activeMetadataPath, backupMetadataPath);

        tempModelPath = `${activeModelPath}.${candidateId}.tmp`;
        tempMetadataPath = `${activeMetadataPath}.${candidateId}.tmp`;
        fs.copyFileSync(candidateModelPath, tempModelPath);
        fs.copyFileSync(candidateMetadataPath, tempMetadataPath);
        await validateModelCandidateFiles(modelId, tempModelPath, tempMetadataPath);

        await releaseLoadedModelSessions();
        promotionStarted = true;
        if (hadActiveModel) fs.unlinkSync(activeModelPath);
        if (hadActiveMetadata) fs.unlinkSync(activeMetadataPath);
        fs.renameSync(tempModelPath, activeModelPath);
        fs.renameSync(tempMetadataPath, activeMetadataPath);
        tempModelPath = null;
        tempMetadataPath = null;

        const reloadedModels = await initializeModels(true);
        const promotedModel = reloadedModels.find((model) => model.id === modelId);
        if (
          !promotedModel?.loaded ||
          promotedModel.structuralStatus !== 'Verified'
        ) {
          throw new Error(
            promotedModel?.loadError || 'Promoted candidate failed active model verification.'
          );
        }
        manifest.promotedAt = new Date().toISOString();
        writeCandidateManifest(manifest);
        res.json({
          ok: true,
          modelId,
          candidateId,
          backupDirectory: path.relative(process.cwd(), backupDir),
          accuracyStatus: promotedModel.accuracyStatus,
          models: reloadedModels,
        });
      } catch (err) {
        let rollbackError: string | null = null;
        try {
          if (tempModelPath && fs.existsSync(tempModelPath)) fs.unlinkSync(tempModelPath);
          if (tempMetadataPath && fs.existsSync(tempMetadataPath)) fs.unlinkSync(tempMetadataPath);
          if (promotionStarted) {
            if (activeModelPath && fs.existsSync(activeModelPath)) fs.unlinkSync(activeModelPath);
            if (activeMetadataPath && fs.existsSync(activeMetadataPath)) fs.unlinkSync(activeMetadataPath);
            if (hadActiveModel && activeModelPath && backupModelPath) {
              fs.copyFileSync(backupModelPath, activeModelPath);
            }
            if (hadActiveMetadata && activeMetadataPath && backupMetadataPath) {
              fs.copyFileSync(backupMetadataPath, activeMetadataPath);
            }
          }
          await initializeModels(true);
        } catch (restoreErr) {
          rollbackError = restoreErr instanceof Error
            ? restoreErr.message
            : 'Could not restore the previous active model files.';
        }
        res.status(500).json({
          error: err instanceof Error ? err.message : 'Candidate promotion failed.',
          rollbackError,
        });
      }
    }
  );

  app.post('/api/models/verify', requireModelAdmin, imageUpload.single('image'), async (req, res) => {
    const modelId = req.body?.modelId;
    const file = req.file;
    if (!isModelSlotId(modelId)) {
      res.status(400).json({ error: 'Invalid modelId.' });
      return;
    }
    if (!file || !validateImageMagicBytes(file.buffer)) {
      res.status(400).json({ error: 'Upload a valid real image sample for inference.' });
      return;
    }
    try {
      const result = await verifyModelInference(modelId, file.buffer);
      res.json({
        ...result,
        accuracyStatus: 'Not Independently Evaluated',
      });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Model verification failed.',
      });
    }
  });

  app.post('/api/models/benchmark', requireModelAdmin, async (req, res) => {
    const modelId = req.body?.modelId;
    const runs = Math.min(50, Math.max(5, Number(req.body?.runs) || 20));
    if (!isModelSlotId(modelId)) {
      res.status(400).json({ error: 'Invalid modelId.' });
      return;
    }
    try {
      const result = await benchmarkLoadedModel(modelId, runs);
      res.json(result);
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Benchmark failed.',
      });
    }
  });

  app.get('/api/research', (_req, res) => {
    const primaryExpPath = resolveSafePath(MODELS_DIR, 'experiment_results.json');
    const fallbackExpPath = resolveSafePath(MODELS_DIR, 'defect_experiment_results.json');
    const expPath = fs.existsSync(primaryExpPath) ? primaryExpPath : fallbackExpPath;
    const sourceFile = fs.existsSync(primaryExpPath)
      ? 'models/experiment_results.json'
      : 'models/defect_experiment_results.json';
    const datasets = scanDatasetFolders();

    if (!fs.existsSync(expPath)) {
      const emptyPayload: ExperimentResultsPayload = {
        available: false,
        sourceFile: 'models/experiment_results.json',
        datasetAudit: null,
        results: [],
        conditionBreakdown: [],
        generatedAt: null,
        seed: null,
        message:
          datasets.defects.length === 0
            ? 'No labelled dataset or training experiment output found yet. Place class folders in datasets/defects/ and run the reproducible Python training & evaluation pipeline in ml/.'
            : `Detected dataset folders (${datasets.defects.join(', ')}) in datasets/defects/. Run python3 ml/evaluate_conditions.py to generate verified experiment metrics.`,
      };
      res.json({ ...emptyPayload, datasetsDetected: datasets });
      return;
    }

    try {
      const parsed = JSON.parse(fs.readFileSync(expPath, 'utf-8')) as Omit<
        ExperimentResultsPayload,
        'available' | 'sourceFile' | 'message'
      >;
      res.json({
        available: true,
        sourceFile,
        message: `Loaded verified experimental results from ${sourceFile}.`,
        datasetsDetected: datasets,
        ...parsed,
      });
    } catch (err) {
      res.status(500).json({
        available: false,
        sourceFile,
        datasetAudit: null,
        results: [],
        conditionBreakdown: [],
        generatedAt: null,
        seed: null,
        datasetsDetected: datasets,
        message: `Failed to parse ${sourceFile}: ${err instanceof Error ? err.message : 'Invalid JSON'}`,
      });
    }
  });

  app.get('/api/settings', (_req, res) => {
    res.json(loadSettings());
  });

  app.put('/api/settings', (req, res) => {
    try {
      if (req.body?.reset === true) {
        const saved = saveSettings(DEFAULT_CALIBRATION_SETTINGS);
        res.json(saved);
        return;
      }
      const patch = validateSettingsPatch(req.body || {});
      const saved = saveSettings(patch);
      res.json(saved);
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Invalid settings payload.',
      });
    }
  });

  app.get('/api/sessions', (_req, res) => {
    res.json(loadSessions());
  });

  app.post('/api/sessions', (req, res) => {
    const now = new Date().toISOString();
    const id = `LSL-${new Date().toISOString().slice(0, 10).replace(/-/g, '')}-${crypto
      .randomBytes(2)
      .toString('hex')
      .toUpperCase()}`;

    const session: InspectionSession = {
      id,
      title: sanitizeText(req.body?.title, 120) || `Fabric Inspection ${id}`,
      createdAt: now,
      updatedAt: now,
      durationMs: 0,
      cameraLabel: sanitizeText(req.body?.cameraLabel, 120) || null,
      operatorNote: sanitizeText(req.body?.operatorNote, 400),
      sections: [],
      summary: {
        totalSections: 0,
        analyzedSections: 0,
        noDefectDetectedSections: 0,
        normalSections: 0,
        defectiveSections: 0,
        needsReviewSections: 0,
        pendingSections: 0,
        failedSections: 0,
        totalLocalizedDetections: 0,
        totalConfirmedDefects: 0,
        defectBreakdown: {},
        avgProcessingMs: null,
      },
    };
    const saved = upsertSession(session);
    res.status(201).json(saved);
  });

  app.get('/api/sessions/:id', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      res.status(404).json({ error: 'Inspection session not found.' });
      return;
    }
    res.json(session);
  });

  app.patch('/api/sessions/:id', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      res.status(404).json({ error: 'Inspection session not found.' });
      return;
    }
    if (typeof req.body?.title === 'string') {
      session.title = sanitizeText(req.body.title, 120) || session.title;
    }
    if (typeof req.body?.operatorNote === 'string') {
      session.operatorNote = sanitizeText(req.body.operatorNote, 400);
    }
    if (typeof req.body?.cameraLabel === 'string') {
      session.cameraLabel = sanitizeText(req.body.cameraLabel, 120) || session.cameraLabel;
    }
    if (typeof req.body?.durationMs === 'number' && Number.isFinite(req.body.durationMs)) {
      session.durationMs = Math.max(0, Math.round(req.body.durationMs));
    }
    const saved = upsertSession(session);
    res.json(saved);
  });

  app.delete('/api/sessions/:id', (req, res) => {
    const ok = deleteSessionById(req.params.id);
    if (!ok) {
      res.status(404).json({ error: 'Inspection session not found.' });
      return;
    }
    res.json({ ok: true });
  });

  app.post('/api/sessions/:id/sections', imageUpload.single('image'), async (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      res.status(404).json({ error: 'Inspection session not found.' });
      return;
    }

    const file = req.file;
    if (!file) {
      res.status(400).json({ error: 'No fabric image file was uploaded.' });
      return;
    }

    const ext = path.extname(file.originalname).toLowerCase();
    const detectedFormat = validateImageMagicBytes(file.buffer);
    if (!detectedFormat || (ext && !['.jpg', '.jpeg', '.png'].includes(ext))) {
      res.status(400).json({
        error: 'Unsupported image format. Please upload a valid JPG, JPEG, or PNG image.',
      });
      return;
    }

    const settings = loadSettings();
    const source = req.body?.source === 'webcam' ? 'webcam' : 'upload';
    const forceConfirm = req.body?.forceConfirm === 'true';
    const allowSevereOverride = forceConfirm && req.body?.allowSevereOverride === 'true';
    const applyEnhancement = req.body?.applyEnhancement === 'true';
    const skipDuplicateCheck = req.body?.skipDuplicateCheck === 'true';
    const replaceSectionId = sanitizeText(req.body?.replaceSectionId, 64);

    try {
      const sectionId = replaceSectionId || `SEC-${crypto.randomBytes(4).toString('hex').toUpperCase()}`;
      const result = await runSectionInference(file.buffer, sectionId, settings, {
        applyEnhancement: forceConfirm && applyEnhancement,
        stopOnQualityGate: !forceConfirm,
        allowSevereQualityOverride: allowSevereOverride,
      });

      const { analysis } = result;
      if (result.qualityGateTriggered || !result.inference) {
        const previewDataUrl = await createPreviewDataUrl(file.buffer);
        const isSevere = analysis.qualityMetrics.qualitySeverity === 'severe_failure';
        res.status(422).json({
          code: isSevere ? 'QUALITY_FAILURE' : 'QUALITY_WARNING',
          status: 'Poor Image Quality',
          qualityMetrics: analysis.qualityMetrics,
          reasons: analysis.qualityMetrics.rejectionReasons,
          previewDataUrl,
          stageTrace: result.stageTrace,
          message: isSevere
            ? 'Severe image quality issue detected. Recapturing or uploading a clearer fabric photo is strongly recommended.'
            : 'Minor image quality warnings detected. Review the lighting guidance or confirm to continue with warnings recorded.',
        });
        return;
      }

      const { inference } = result;

      // Duplicate capture check against most recent section (unless retaking or skipped)
      if (!skipDuplicateCheck && !replaceSectionId && session.sections.length > 0) {
        const lastSection = session.sections[session.sections.length - 1];
        const dist = hammingDistanceHex(analysis.dhash, lastSection.dhash);
        if (dist <= settings.duplicateHammingThreshold) {
          res.status(409).json({
            code: 'DUPLICATE_SECTION',
            hammingDistance: dist,
            message:
              'Captured image matches the previous fabric section. Move fabric to a new section before capturing.',
          });
          return;
        }
      }

      const savedExt = detectedFormat === 'png' ? 'png' : 'jpg';
      const storedFilename = `${sectionId}.${savedExt}`;
      const storedPath = resolveSafePath(UPLOADS_DIR, storedFilename);
      const otherExt = savedExt === 'png' ? 'jpg' : 'png';
      try {
        const otherPath = resolveSafePath(UPLOADS_DIR, `${sectionId}.${otherExt}`);
        if (fs.existsSync(otherPath)) fs.unlinkSync(otherPath);
        const oldVisionPath = resolveSafePath(UPLOADS_DIR, `${sectionId}_vision.png`);
        if (fs.existsSync(oldVisionPath)) fs.unlinkSync(oldVisionPath);
      } catch {
        // ignore cleanup
      }
      fs.writeFileSync(storedPath, file.buffer);

      const uploadWarning =
        analysis.qualityMetrics.issues.length > 0
          ? `[${analysis.qualityMetrics.qualitySeverity === 'severe_failure' ? 'Severe Quality Warning' : 'Minor Quality Warning'}] ${analysis.qualityMetrics.issues.map((i) => `${i.title}: ${i.explanation}`).join(' | ')}`
          : null;

      let existingIndex = -1;
      if (replaceSectionId) {
        existingIndex = session.sections.findIndex((s) => s.id === replaceSectionId);
      }

      const sectionIndex =
        existingIndex >= 0
          ? session.sections[existingIndex].sectionIndex
          : session.sections.length + 1;

      const record: SectionRecord = {
        id: sectionId,
        sessionId: session.id,
        sectionIndex,
        capturedAt: new Date().toISOString(),
        source,
        originalFilename: path.basename(file.originalname) || storedFilename,
        originalImageUrl: `/api/uploads/${storedFilename}?v=${Date.now()}`,
        enhancedImageUrl: inference.enhancedImageUrl,
        enhancementApplied: inference.enhancementApplied,
        enhancementMethod: inference.enhancementMethod,
        enhancementNote: inference.enhancementNote,
        annotatedImageUrl: inference.annotatedImageUrl,
        dhash: analysis.dhash,
        qualityMetrics: analysis.qualityMetrics,
        uploadWarning,
        status: inference.status,
        defectCategory: inference.defectCategory,
        confidence: inference.confidence,
        classProbabilities: inference.classProbabilities,
        defectBoxes: inference.defectBoxes,
        localizationMode: inference.localizationMode,
        materialPrediction: inference.materialPrediction,
        materialConfidence: inference.materialConfidence,
        materialStatus: inference.materialStatus,
        materialProbabilities: inference.materialProbabilities,
        stageTrace: inference.stageTrace,
        timings: inference.timings,
        modelSnapshot: inference.modelSnapshot,
        errorMessage: inference.errorMessage,
      };

      if (existingIndex >= 0) {
        session.sections[existingIndex] = record;
      } else {
        session.sections.push(record);
      }

      const createdAtMs = new Date(session.createdAt).getTime();
      session.durationMs = Math.max(0, Date.now() - createdAtMs);

      const updatedSession = upsertSession(session);
      res.status(201).json({ section: record, session: updatedSession });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Failed to process fabric section.',
      });
    }
  });

  app.post('/api/sessions/:id/sections/inspect-stream', imageUpload.single('image'), async (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      res.status(404).json({ error: 'Inspection session not found.' });
      return;
    }

    const file = req.file;
    if (!file) {
      res.status(400).json({ error: 'No fabric image file was uploaded.' });
      return;
    }

    const ext = path.extname(file.originalname).toLowerCase();
    const detectedFormat = validateImageMagicBytes(file.buffer);
    if (!detectedFormat || (ext && !['.jpg', '.jpeg', '.png'].includes(ext))) {
      res.status(400).json({
        error: 'Unsupported image format. Please upload a valid JPG, JPEG, or PNG image.',
      });
      return;
    }

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();

    const sendEvent = (event: string, payload: unknown) => {
      if (res.writableEnded) return;
      res.write(`event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`);
    };

    const settings = loadSettings();
    const source = req.body?.source === 'webcam' ? 'webcam' : 'upload';
    const forceConfirm = req.body?.forceConfirm === 'true';
    const allowSevereOverride = forceConfirm && req.body?.allowSevereOverride === 'true';
    const applyEnhancement = req.body?.applyEnhancement === 'true';
    const skipDuplicateCheck = req.body?.skipDuplicateCheck === 'true';
    const replaceSectionId = sanitizeText(req.body?.replaceSectionId, 64);

    try {
      const sectionId = replaceSectionId || `SEC-${crypto.randomBytes(4).toString('hex').toUpperCase()}`;
      const result = await runSectionInference(file.buffer, sectionId, settings, {
        applyEnhancement: forceConfirm && applyEnhancement,
        stopOnQualityGate: !forceConfirm,
        allowSevereQualityOverride: allowSevereOverride,
        onStage: (evt) => sendEvent('stage', evt),
      });

      const { analysis } = result;
      if (result.qualityGateTriggered || !result.inference) {
        const previewDataUrl = await createPreviewDataUrl(file.buffer);
        const isSevere = analysis.qualityMetrics.qualitySeverity === 'severe_failure';
        sendEvent('quality_warning', {
          code: isSevere ? 'QUALITY_FAILURE' : 'QUALITY_WARNING',
          status: 'Poor Image Quality',
          qualityMetrics: analysis.qualityMetrics,
          reasons: analysis.qualityMetrics.rejectionReasons,
          previewDataUrl,
          stageTrace: result.stageTrace,
          message: isSevere
            ? 'Severe image quality issue detected. Recapturing or uploading a clearer fabric photo is strongly recommended.'
            : 'Minor image quality warnings detected. Review the lighting guidance or confirm to continue with warnings recorded.',
        });
        res.end();
        return;
      }

      const { inference } = result;
      if (!skipDuplicateCheck && !replaceSectionId && session.sections.length > 0) {
        const lastSection = session.sections[session.sections.length - 1];
        const dist = hammingDistanceHex(analysis.dhash, lastSection.dhash);
        if (dist <= settings.duplicateHammingThreshold) {
          sendEvent('duplicate', {
            code: 'DUPLICATE_SECTION',
            hammingDistance: dist,
            message:
              'Captured image matches the previous fabric section. Move fabric to a new section before capturing.',
          });
          res.end();
          return;
        }
      }

      const savedExt = detectedFormat === 'png' ? 'png' : 'jpg';
      const storedFilename = `${sectionId}.${savedExt}`;
      const storedPath = resolveSafePath(UPLOADS_DIR, storedFilename);
      const otherExt = savedExt === 'png' ? 'jpg' : 'png';
      try {
        const otherPath = resolveSafePath(UPLOADS_DIR, `${sectionId}.${otherExt}`);
        if (fs.existsSync(otherPath)) fs.unlinkSync(otherPath);
        const oldVisionPath = resolveSafePath(UPLOADS_DIR, `${sectionId}_vision.png`);
        if (fs.existsSync(oldVisionPath)) fs.unlinkSync(oldVisionPath);
      } catch {
        // ignore cleanup
      }
      fs.writeFileSync(storedPath, file.buffer);

      const uploadWarning =
        analysis.qualityMetrics.issues.length > 0
          ? `[${analysis.qualityMetrics.qualitySeverity === 'severe_failure' ? 'Severe Quality Warning' : 'Minor Quality Warning'}] ${analysis.qualityMetrics.issues.map((i) => `${i.title}: ${i.explanation}`).join(' | ')}`
          : null;

      let existingIndex = -1;
      if (replaceSectionId) {
        existingIndex = session.sections.findIndex((s) => s.id === replaceSectionId);
      }

      const sectionIndex =
        existingIndex >= 0
          ? session.sections[existingIndex].sectionIndex
          : session.sections.length + 1;

      const record: SectionRecord = {
        id: sectionId,
        sessionId: session.id,
        sectionIndex,
        capturedAt: new Date().toISOString(),
        source,
        originalFilename: path.basename(file.originalname) || storedFilename,
        originalImageUrl: `/api/uploads/${storedFilename}?v=${Date.now()}`,
        enhancedImageUrl: inference.enhancedImageUrl,
        enhancementApplied: inference.enhancementApplied,
        enhancementMethod: inference.enhancementMethod,
        enhancementNote: inference.enhancementNote,
        annotatedImageUrl: inference.annotatedImageUrl,
        dhash: analysis.dhash,
        qualityMetrics: analysis.qualityMetrics,
        uploadWarning,
        status: inference.status,
        defectCategory: inference.defectCategory,
        confidence: inference.confidence,
        classProbabilities: inference.classProbabilities,
        defectBoxes: inference.defectBoxes,
        localizationMode: inference.localizationMode,
        materialPrediction: inference.materialPrediction,
        materialConfidence: inference.materialConfidence,
        materialStatus: inference.materialStatus,
        materialProbabilities: inference.materialProbabilities,
        stageTrace: inference.stageTrace,
        timings: inference.timings,
        modelSnapshot: inference.modelSnapshot,
        errorMessage: inference.errorMessage,
      };

      if (existingIndex >= 0) {
        session.sections[existingIndex] = record;
      } else {
        session.sections.push(record);
      }

      const createdAtMs = new Date(session.createdAt).getTime();
      session.durationMs = Math.max(0, Date.now() - createdAtMs);

      const updatedSession = upsertSession(session);
      sendEvent('completed', {
        section: record,
        session: updatedSession,
        stageTrace: inference.stageTrace,
      });
      res.end();
    } catch (err) {
      sendEvent('error', {
        error: err instanceof Error ? err.message : 'Failed to process fabric section.',
      });
      res.end();
    }
  });

  app.post('/api/sessions/:id/sections/:sectionId/reanalyze', async (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      res.status(404).json({ error: 'Inspection session not found.' });
      return;
    }
    const idx = session.sections.findIndex((s) => s.id === req.params.sectionId);
    if (idx < 0) {
      res.status(404).json({ error: 'Section not found.' });
      return;
    }
    const section = session.sections[idx];
    try {
      const fname = extractUploadFilename(section.originalImageUrl);
      if (!fname) {
        res.status(404).json({ error: 'Original section image path is missing.' });
        return;
      }
      const filePath = resolveSafePath(UPLOADS_DIR, fname);
      if (!fs.existsSync(filePath)) {
        res.status(404).json({ error: 'Original section image file is missing on disk.' });
        return;
      }
      const buffer = fs.readFileSync(filePath);
      const settings = loadSettings();
      const { analysis, inference } = await runSectionInference(buffer, section.id, settings, {
        applyEnhancement: section.enhancementApplied,
        stopOnQualityGate: false,
        allowSevereQualityOverride: true,
      });
      if (!inference) {
        throw new Error('Inference did not complete during reanalysis.');
      }
      const uploadWarning =
        analysis.qualityMetrics.issues.length > 0
          ? `[${analysis.qualityMetrics.qualitySeverity === 'severe_failure' ? 'Severe Quality Warning' : 'Minor Quality Warning'}] ${analysis.qualityMetrics.issues.map((i) => `${i.title}: ${i.explanation}`).join(' | ')}`
          : null;
      session.sections[idx] = {
        ...section,
        qualityMetrics: analysis.qualityMetrics,
        uploadWarning,
        enhancedImageUrl: inference.enhancedImageUrl,
        enhancementApplied: inference.enhancementApplied,
        enhancementMethod: inference.enhancementMethod,
        enhancementNote: inference.enhancementNote,
        annotatedImageUrl: inference.annotatedImageUrl,
        status: inference.status,
        defectCategory: inference.defectCategory,
        confidence: inference.confidence,
        classProbabilities: inference.classProbabilities,
        defectBoxes: inference.defectBoxes,
        localizationMode: inference.localizationMode,
        materialPrediction: inference.materialPrediction,
        materialConfidence: inference.materialConfidence,
        materialStatus: inference.materialStatus,
        materialProbabilities: inference.materialProbabilities,
        stageTrace: inference.stageTrace,
        timings: inference.timings,
        modelSnapshot: inference.modelSnapshot,
        errorMessage: inference.errorMessage,
      };
      const updated = upsertSession(session);
      res.json({ section: session.sections[idx], session: updated });
    } catch (err) {
      res.status(500).json({
        error: err instanceof Error ? err.message : 'Reanalysis failed.',
      });
    }
  });

  app.post('/api/sessions/:id/sections/:sectionId/visual-inspect', async (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      res.status(404).json({ error: 'Inspection session not found.' });
      return;
    }
    const idx = session.sections.findIndex((s) => s.id === req.params.sectionId);
    if (idx < 0) {
      res.status(404).json({ error: 'Section not found.' });
      return;
    }
    const section = session.sections[idx];
    try {
      const fname = extractUploadFilename(section.originalImageUrl);
      if (!fname) {
        res.status(404).json({ error: 'Original section image path is missing.' });
        return;
      }
      const filePath = resolveSafePath(UPLOADS_DIR, fname);
      if (!fs.existsSync(filePath)) {
        res.status(404).json({ error: 'Original section image file is missing on disk.' });
        return;
      }
      const buffer = fs.readFileSync(filePath);
      const visualInspection = await runVisualDefectInspection(buffer, section);
      session.sections[idx] = {
        ...section,
        visualInspection,
      };
      const updated = upsertSession(session);
      res.json({
        section: session.sections[idx],
        session: updated,
        visualInspection,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Visual defect inspection failed.';
      const statusCode = msg.includes('GEMINI_API_KEY') ? 503 : 500;
      res.status(statusCode).json({ error: msg });
    }
  });

  app.patch('/api/sessions/:id/sections/:sectionId/verification', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      res.status(404).json({ error: 'Inspection session not found.' });
      return;
    }
    const idx = session.sections.findIndex((s) => s.id === req.params.sectionId);
    if (idx < 0) {
      res.status(404).json({ error: 'Section not found.' });
      return;
    }

    const section = session.sections[idx];
    const allowedGroundTruths: ActualDefectGroundTruth[] = [
      'unreviewed',
      'broken_end',
      'hole',
      'oil_spot',
      'multiple',
      'defect_free',
    ];
    const allowedVerdicts: BoxReviewVerdict[] = [
      'unreviewed',
      'match',
      'false_positive',
    ];

    const rawGroundTruth = req.body?.groundTruth;
    if (
      typeof rawGroundTruth !== 'string' ||
      !allowedGroundTruths.includes(rawGroundTruth as ActualDefectGroundTruth)
    ) {
      res.status(400).json({ error: 'Invalid groundTruth verification category.' });
      return;
    }

    const rawVerdicts = Array.isArray(req.body?.boxVerdicts)
      ? req.body.boxVerdicts
      : [];
    const boxVerdicts: BoxReviewVerdict[] = section.defectBoxes.map((_, boxIdx) => {
      const val = rawVerdicts[boxIdx];
      return typeof val === 'string' &&
        allowedVerdicts.includes(val as BoxReviewVerdict)
        ? (val as BoxReviewVerdict)
        : 'unreviewed';
    });

    const parsedMissed = Number(req.body?.missedDefects ?? 0);
    if (!Number.isInteger(parsedMissed) || parsedMissed < 0 || parsedMissed > 50) {
      res.status(400).json({
        error: 'missedDefects must be an integer between 0 and 50.',
      });
      return;
    }

    const verification: SectionVerification = {
      groundTruth: rawGroundTruth as ActualDefectGroundTruth,
      boxVerdicts,
      missedDefects: parsedMissed,
      notes: sanitizeText(req.body?.notes, 400),
      verifiedAt: new Date().toISOString(),
    };

    session.sections[idx] = {
      ...section,
      verification,
    };
    const updated = upsertSession(session);
    res.json({ section: session.sections[idx], session: updated });
  });

  app.post('/api/sessions/:id/analyze-all', async (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      res.status(404).json({ error: 'Inspection session not found.' });
      return;
    }
    const settings = loadSettings();
    for (let i = 0; i < session.sections.length; i++) {
      const sec = session.sections[i];
      const fname = extractUploadFilename(sec.originalImageUrl);
      if (!fname) continue;
      const filePath = resolveSafePath(UPLOADS_DIR, fname);
      if (!fs.existsSync(filePath)) continue;
      const buffer = fs.readFileSync(filePath);
      const { analysis, inference } = await runSectionInference(buffer, sec.id, settings, {
        applyEnhancement: sec.enhancementApplied,
        stopOnQualityGate: false,
        allowSevereQualityOverride: true,
      });
      if (!inference) continue;
      const uploadWarning =
        analysis.qualityMetrics.issues.length > 0
          ? `[${analysis.qualityMetrics.qualitySeverity === 'severe_failure' ? 'Severe Quality Warning' : 'Minor Quality Warning'}] ${analysis.qualityMetrics.issues.map((item) => `${item.title}: ${item.explanation}`).join(' | ')}`
          : null;
      session.sections[i] = {
        ...sec,
        qualityMetrics: analysis.qualityMetrics,
        uploadWarning,
        enhancedImageUrl: inference.enhancedImageUrl,
        enhancementApplied: inference.enhancementApplied,
        enhancementMethod: inference.enhancementMethod,
        enhancementNote: inference.enhancementNote,
        annotatedImageUrl: inference.annotatedImageUrl,
        status: inference.status,
        defectCategory: inference.defectCategory,
        confidence: inference.confidence,
        classProbabilities: inference.classProbabilities,
        defectBoxes: inference.defectBoxes,
        localizationMode: inference.localizationMode,
        materialPrediction: inference.materialPrediction,
        materialConfidence: inference.materialConfidence,
        materialStatus: inference.materialStatus,
        materialProbabilities: inference.materialProbabilities,
        stageTrace: inference.stageTrace,
        timings: inference.timings,
        modelSnapshot: inference.modelSnapshot,
        errorMessage: inference.errorMessage,
      };
    }
    const updated = upsertSession(session);
    res.json(updated);
  });

  app.delete('/api/sessions/:id/sections/:sectionId', (req, res) => {
    const session = getSessionById(req.params.id);
    if (!session) {
      res.status(404).json({ error: 'Inspection session not found.' });
      return;
    }
    const target = session.sections.find((s) => s.id === req.params.sectionId);
    if (!target) {
      res.status(404).json({ error: 'Section not found.' });
      return;
    }

    for (const url of [
      target.originalImageUrl,
      target.enhancedImageUrl,
      target.annotatedImageUrl,
      target.visualInspection?.annotatedImageUrl,
    ]) {
      const fname = extractUploadFilename(url);
      if (fname) {
        try {
          const full = resolveSafePath(UPLOADS_DIR, fname);
          if (fs.existsSync(full)) fs.unlinkSync(full);
        } catch {
          // ignore
        }
      }
    }

    session.sections = session.sections
      .filter((s) => s.id !== req.params.sectionId)
      .map((s, idx) => ({ ...s, sectionIndex: idx + 1 }));

    const updated = upsertSession(session);
    res.json(updated);
  });

  app.get('/api/uploads/:filename', (req, res) => {
    try {
      const safePath = resolveSafePath(UPLOADS_DIR, req.params.filename);
      if (!fs.existsSync(safePath)) {
        res.status(404).json({ error: 'File not found.' });
        return;
      }
      res.setHeader('Cache-Control', 'no-store, must-revalidate');
      res.sendFile(safePath);
    } catch {
      res.status(400).json({ error: 'Invalid filename.' });
    }
  });

  // Global error handler for multer / JSON / unexpected errors
  app.use(
    (
      err: Error,
      _req: express.Request,
      res: express.Response,
      _next: express.NextFunction
    ) => {
      if (err instanceof multer.MulterError) {
        res.status(400).json({ error: `Upload error: ${err.message}` });
        return;
      }
      res.status(500).json({ error: err.message || 'Internal server error.' });
    }
  );

  // Vite dev middleware vs production static dist
  if (process.env.LOOMSIGHT_DISABLE_VITE !== '1') {
    if (process.env.NODE_ENV !== 'production') {
      const { createServer: createViteServer } = await import('vite');
      const vite = await createViteServer({
        server: { middlewareMode: true, allowedHosts: true },
        appType: 'spa',
      });
      app.use(vite.middlewares);
    } else {
      const distPath = path.resolve(process.cwd(), 'dist');
      app.use(express.static(distPath));
      app.get('*', (_req, res) => {
        res.sendFile(path.resolve(distPath, 'index.html'));
      });
    }
  }

  app.listen(PORT, HOST, () => {
    const browserHost =
      HOST === '0.0.0.0' || HOST === '::' ? '127.0.0.1' : HOST;
    const formattedHost = browserHost.includes(':')
      ? `[${browserHost}]`
      : browserHost;
    console.log(`LoomSight Lab server listening on http://${formattedHost}:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Fatal server startup error:', err);
  process.exit(1);
});
