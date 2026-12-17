// TEMPORARY DIRECT LOCALIZER UPLOADER — safe to remove after Phase 2 verification
import crypto from 'crypto';
import fs from 'fs';
import os from 'os';
import path from 'path';
import type { ModelMetadata } from '../src/types/inspection.ts';
import { MODELS_DIR, resolveSafePath } from './storage.ts';

export const DIRECT_LOCALIZER_ONNX_FILENAME = 'defect_localizer_finetuned.onnx';
export const DIRECT_LOCALIZER_META_FILENAME = 'defect_localizer_finetuned.meta.json';
export const EXPECTED_LOCALIZER_CLASSES = ['broken_end', 'hole', 'oil_spot'] as const;
export const EXPECTED_LOCALIZER_ONNX_BYTES = 12_622_233;
export const EXPECTED_LOCALIZER_META_BYTES = 1_255;
export const MIN_LOCALIZER_ONNX_BYTES = 1_000_000;
export const MAX_LOCALIZER_ONNX_BYTES = 25 * 1024 * 1024;
export const MIN_LOCALIZER_META_BYTES = 50;
export const MAX_LOCALIZER_META_BYTES = 64 * 1024;
export const OVERWRITE_CONFIRMATION_VALUE = 'REPLACE_EXISTING_LOCALIZER';

export interface UploadedLocalizerTempFile {
  originalname: string;
  path: string;
  size: number;
}

export interface DirectLocalizerStructure {
  architecture: string;
  parameterCount: number | null;
  inputName: string | null;
  inputDimensions: (number | string)[];
  inputLayout: string;
  outputNames: string[];
  outputDimensions: Record<string, (number | string)[]>;
  classMapping: Array<{ id: number; name: string }>;
  preprocessingRequirements: string;
}

export interface DirectLocalizerDiskStatus {
  adminTokenConfigured: boolean;
  onnx: {
    filename: string;
    exists: boolean;
    sizeBytes: number | null;
    expectedBytes: number;
  };
  metadata: {
    filename: string;
    exists: boolean;
    sizeBytes: number | null;
    expectedBytes: number;
  };
}

export class DirectUploadHttpError extends Error {
  status: number;
  code: string;
  details?: Record<string, unknown>;

  constructor(
    status: number,
    code: string,
    message: string,
    details?: Record<string, unknown>
  ) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export function verifyConfiguredAdminToken(
  configuredToken: string | undefined,
  authorizationHeader: string | undefined
): { ok: true } | { ok: false; status: number; code: string; error: string } {
  const secret = configuredToken?.trim() || '';
  if (!secret) {
    return {
      ok: false,
      status: 403,
      code: 'ADMIN_TOKEN_NOT_CONFIGURED',
      error:
        'LOOMSIGHT_MODEL_ADMIN_TOKEN is not configured on the server. Set LOOMSIGHT_MODEL_ADMIN_TOKEN before uploading directly to models/.',
    };
  }

  const bearer = authorizationHeader || '';
  const providedToken = bearer.startsWith('Bearer ')
    ? bearer.slice('Bearer '.length).trim()
    : '';
  const expected = Buffer.from(secret);
  const provided = Buffer.from(providedToken);

  if (
    expected.length === 0 ||
    expected.length !== provided.length ||
    !crypto.timingSafeEqual(expected, provided)
  ) {
    return {
      ok: false,
      status: 403,
      code: 'INVALID_ADMIN_TOKEN',
      error: 'Valid LOOMSIGHT_MODEL_ADMIN_TOKEN Bearer authorization is required.',
    };
  }

  return { ok: true };
}

export function getDirectLocalizerDiskStatus(
  modelsDir = MODELS_DIR
): DirectLocalizerDiskStatus {
  const onnxPath = resolveSafePath(modelsDir, DIRECT_LOCALIZER_ONNX_FILENAME);
  const metaPath = resolveSafePath(modelsDir, DIRECT_LOCALIZER_META_FILENAME);

  const onnxExists = fs.existsSync(onnxPath);
  const metaExists = fs.existsSync(metaPath);

  return {
    adminTokenConfigured: Boolean(process.env.LOOMSIGHT_MODEL_ADMIN_TOKEN?.trim()),
    onnx: {
      filename: DIRECT_LOCALIZER_ONNX_FILENAME,
      exists: onnxExists,
      sizeBytes: onnxExists ? fs.statSync(onnxPath).size : null,
      expectedBytes: EXPECTED_LOCALIZER_ONNX_BYTES,
    },
    metadata: {
      filename: DIRECT_LOCALIZER_META_FILENAME,
      exists: metaExists,
      sizeBytes: metaExists ? fs.statSync(metaPath).size : null,
      expectedBytes: EXPECTED_LOCALIZER_META_BYTES,
    },
  };
}

function normalizeAndValidateFilename(originalname: string): string {
  const trimmed = originalname.trim();
  if (
    !trimmed ||
    trimmed.includes('/') ||
    trimmed.includes('\\') ||
    trimmed.includes('..') ||
    path.basename(trimmed) !== trimmed
  ) {
    throw new DirectUploadHttpError(
      400,
      'INVALID_FILENAME',
      `Invalid filename "${originalname}". Only exact basenames ${DIRECT_LOCALIZER_ONNX_FILENAME} and ${DIRECT_LOCALIZER_META_FILENAME} are accepted.`
    );
  }
  if (
    trimmed !== DIRECT_LOCALIZER_ONNX_FILENAME &&
    trimmed !== DIRECT_LOCALIZER_META_FILENAME
  ) {
    throw new DirectUploadHttpError(
      400,
      'UNEXPECTED_FILENAME',
      `Unexpected filename "${trimmed}". Only ${DIRECT_LOCALIZER_ONNX_FILENAME} and ${DIRECT_LOCALIZER_META_FILENAME} are allowed.`
    );
  }
  return trimmed;
}

export async function processDirectLocalizerUpload(params: {
  files: UploadedLocalizerTempFile[];
  modelsDir?: string;
  confirmOverwrite?: string;
  declaredOnnxSize?: number | null;
  declaredMetaSize?: number | null;
  validatePair: (modelPath: string, metadataPath: string) => Promise<DirectLocalizerStructure>;
  beforeActivate: () => Promise<void>;
  afterActivate: () => Promise<ModelMetadata[]>;
}): Promise<{
  ok: true;
  replacedExistingFiles: string[];
  files: {
    onnx: { filename: string; sizeBytes: number; matchesExpectedSize: boolean };
    metadata: { filename: string; sizeBytes: number; matchesExpectedSize: boolean };
  };
  structure: DirectLocalizerStructure;
  localizerModel: ModelMetadata | null;
  models: ModelMetadata[];
}> {
  const modelsDir = path.resolve(params.modelsDir || MODELS_DIR);
  if (!fs.existsSync(modelsDir)) {
    fs.mkdirSync(modelsDir, { recursive: true });
  }

  if (!Array.isArray(params.files) || params.files.length === 0) {
    throw new DirectUploadHttpError(
      400,
      'INCOMPLETE_UPLOAD',
      `Both ${DIRECT_LOCALIZER_ONNX_FILENAME} and ${DIRECT_LOCALIZER_META_FILENAME} must be uploaded together.`
    );
  }

  if (params.files.length > 2) {
    throw new DirectUploadHttpError(
      400,
      'TOO_MANY_FILES',
      `Only the 2 expected files (${DIRECT_LOCALIZER_ONNX_FILENAME} and ${DIRECT_LOCALIZER_META_FILENAME}) are accepted.`
    );
  }

  const byName = new Map<string, UploadedLocalizerTempFile>();
  for (const file of params.files) {
    const exactName = normalizeAndValidateFilename(file.originalname);
    if (byName.has(exactName)) {
      throw new DirectUploadHttpError(
        400,
        'DUPLICATE_FILE',
        `Duplicate upload entry for ${exactName}.`
      );
    }
    byName.set(exactName, file);
  }

  const onnxFile = byName.get(DIRECT_LOCALIZER_ONNX_FILENAME);
  const metaFile = byName.get(DIRECT_LOCALIZER_META_FILENAME);
  if (!onnxFile || !metaFile) {
    throw new DirectUploadHttpError(
      400,
      'INCOMPLETE_UPLOAD',
      `Incomplete upload: both ${DIRECT_LOCALIZER_ONNX_FILENAME} and ${DIRECT_LOCALIZER_META_FILENAME} are required.`
    );
  }

  const onnxDiskSize = fs.existsSync(onnxFile.path)
    ? fs.statSync(onnxFile.path).size
    : 0;
  const metaDiskSize = fs.existsSync(metaFile.path)
    ? fs.statSync(metaFile.path).size
    : 0;

  if (
    onnxDiskSize === 0 ||
    onnxDiskSize < MIN_LOCALIZER_ONNX_BYTES ||
    onnxDiskSize > MAX_LOCALIZER_ONNX_BYTES
  ) {
    throw new DirectUploadHttpError(
      400,
      'INVALID_FILE_SIZE',
      `${DIRECT_LOCALIZER_ONNX_FILENAME} size (${onnxDiskSize.toLocaleString()} bytes) is outside the valid range (${MIN_LOCALIZER_ONNX_BYTES.toLocaleString()}–${MAX_LOCALIZER_ONNX_BYTES.toLocaleString()} bytes).`
    );
  }

  if (
    metaDiskSize === 0 ||
    metaDiskSize < MIN_LOCALIZER_META_BYTES ||
    metaDiskSize > MAX_LOCALIZER_META_BYTES
  ) {
    throw new DirectUploadHttpError(
      400,
      'INVALID_FILE_SIZE',
      `${DIRECT_LOCALIZER_META_FILENAME} size (${metaDiskSize.toLocaleString()} bytes) is outside the valid range (${MIN_LOCALIZER_META_BYTES}–${MAX_LOCALIZER_META_BYTES.toLocaleString()} bytes).`
    );
  }

  if (
    typeof params.declaredOnnxSize === 'number' &&
    Number.isFinite(params.declaredOnnxSize) &&
    params.declaredOnnxSize > 0 &&
    onnxDiskSize !== params.declaredOnnxSize
  ) {
    throw new DirectUploadHttpError(
      400,
      'INCOMPLETE_UPLOAD',
      `Incomplete ONNX upload: expected ${params.declaredOnnxSize} bytes from client, received ${onnxDiskSize} bytes.`
    );
  }

  if (
    typeof params.declaredMetaSize === 'number' &&
    Number.isFinite(params.declaredMetaSize) &&
    params.declaredMetaSize > 0 &&
    metaDiskSize !== params.declaredMetaSize
  ) {
    throw new DirectUploadHttpError(
      400,
      'INCOMPLETE_UPLOAD',
      `Incomplete metadata upload: expected ${params.declaredMetaSize} bytes from client, received ${metaDiskSize} bytes.`
    );
  }

  const targetOnnxPath = resolveSafePath(modelsDir, DIRECT_LOCALIZER_ONNX_FILENAME);
  const targetMetaPath = resolveSafePath(modelsDir, DIRECT_LOCALIZER_META_FILENAME);

  const existingFiles: string[] = [];
  if (fs.existsSync(targetOnnxPath)) existingFiles.push(DIRECT_LOCALIZER_ONNX_FILENAME);
  if (fs.existsSync(targetMetaPath)) existingFiles.push(DIRECT_LOCALIZER_META_FILENAME);

  if (
    existingFiles.length > 0 &&
    params.confirmOverwrite !== OVERWRITE_CONFIRMATION_VALUE
  ) {
    throw new DirectUploadHttpError(
      409,
      'OVERWRITE_CONFIRMATION_REQUIRED',
      `Target file(s) already exist in models/: ${existingFiles.join(', ')}. Explicit authenticated replacement confirmation is required before overwriting.`,
      { existingFiles }
    );
  }

  const stageId = crypto.randomBytes(8).toString('hex');
  const stagedOnnxPath = resolveSafePath(
    modelsDir,
    `.tmp-${stageId}-${DIRECT_LOCALIZER_ONNX_FILENAME}`
  );
  const stagedMetaPath = resolveSafePath(
    modelsDir,
    `.tmp-${stageId}-${DIRECT_LOCALIZER_META_FILENAME}`
  );
  const backupDir = path.join(os.tmpdir(), `loomsight-localizer-backup-${stageId}`);
  const backupOnnxPath = path.join(backupDir, DIRECT_LOCALIZER_ONNX_FILENAME);
  const backupMetaPath = path.join(backupDir, DIRECT_LOCALIZER_META_FILENAME);
  let hadTargetOnnx = false;
  let hadTargetMeta = false;
  let activationStarted = false;

  try {
    fs.copyFileSync(onnxFile.path, stagedOnnxPath);
    fs.copyFileSync(metaFile.path, stagedMetaPath);

    let structure: DirectLocalizerStructure;
    try {
      structure = await params.validatePair(stagedOnnxPath, stagedMetaPath);
    } catch (err) {
      throw new DirectUploadHttpError(
        400,
        'MODEL_VALIDATION_FAILED',
        err instanceof Error ? err.message : 'ONNX or metadata validation failed.'
      );
    }

    hadTargetOnnx = fs.existsSync(targetOnnxPath);
    hadTargetMeta = fs.existsSync(targetMetaPath);
    if (hadTargetOnnx || hadTargetMeta) {
      fs.mkdirSync(backupDir, { recursive: true });
      if (hadTargetOnnx) fs.copyFileSync(targetOnnxPath, backupOnnxPath);
      if (hadTargetMeta) fs.copyFileSync(targetMetaPath, backupMetaPath);
    }

    await params.beforeActivate();
    activationStarted = true;

    fs.renameSync(stagedMetaPath, targetMetaPath);
    fs.renameSync(stagedOnnxPath, targetOnnxPath);

    const models = await params.afterActivate();
    const localizerModel =
      models.find((m) => m.id === 'defect_localizer') ?? null;

    const finalOnnxSize = fs.statSync(targetOnnxPath).size;
    const finalMetaSize = fs.statSync(targetMetaPath).size;

    return {
      ok: true,
      replacedExistingFiles: existingFiles,
      files: {
        onnx: {
          filename: DIRECT_LOCALIZER_ONNX_FILENAME,
          sizeBytes: finalOnnxSize,
          matchesExpectedSize: finalOnnxSize === EXPECTED_LOCALIZER_ONNX_BYTES,
        },
        metadata: {
          filename: DIRECT_LOCALIZER_META_FILENAME,
          sizeBytes: finalMetaSize,
          matchesExpectedSize: finalMetaSize === EXPECTED_LOCALIZER_META_BYTES,
        },
      },
      structure,
      localizerModel,
      models,
    };
  } catch (err) {
    if (activationStarted) {
      try {
        if (hadTargetOnnx && fs.existsSync(backupOnnxPath)) {
          fs.copyFileSync(backupOnnxPath, targetOnnxPath);
        } else if (!hadTargetOnnx && fs.existsSync(targetOnnxPath)) {
          fs.unlinkSync(targetOnnxPath);
        }
        if (hadTargetMeta && fs.existsSync(backupMetaPath)) {
          fs.copyFileSync(backupMetaPath, targetMetaPath);
        } else if (!hadTargetMeta && fs.existsSync(targetMetaPath)) {
          fs.unlinkSync(targetMetaPath);
        }
        await params.afterActivate();
      } catch {
        // Best-effort rollback
      }
    }
    throw err;
  } finally {
    for (const p of [stagedOnnxPath, stagedMetaPath]) {
      if (fs.existsSync(p)) {
        try {
          fs.unlinkSync(p);
        } catch {
          // ignore
        }
      }
    }
    if (fs.existsSync(backupDir)) {
      try {
        fs.rmSync(backupDir, { recursive: true, force: true });
      } catch {
        // ignore
      }
    }
  }
}

export const DIRECT_CHUNK_MAX_BYTES = 2 * 1024 * 1024;
const DIRECT_CHUNK_ROOT = path.join(os.tmpdir(), 'loomsight-direct-localizer-chunks');
const DIRECT_CHUNK_TTL_MS = 30 * 60 * 1000;

interface DirectChunkSessionManifest {
  uploadId: string;
  createdAtMs: number;
  modelsDir: string;
  onnxSize: number;
  metaSize: number;
  receivedOnnxBytes: number;
  nextChunkIndex: number;
  receivedMeta: boolean;
}

function getChunkSessionDir(uploadId: string, rootDir = DIRECT_CHUNK_ROOT): string {
  if (!/^[a-f0-9]{32}$/.test(uploadId)) {
    throw new DirectUploadHttpError(400, 'INVALID_UPLOAD_SESSION', 'Invalid chunk upload session ID.');
  }
  return resolveSafePath(rootDir, uploadId);
}

function sweepExpiredChunkSessions(rootDir = DIRECT_CHUNK_ROOT): void {
  if (!fs.existsSync(rootDir)) return;
  const cutoff = Date.now() - DIRECT_CHUNK_TTL_MS;
  for (const entry of fs.readdirSync(rootDir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const dir = path.join(rootDir, entry.name);
    try {
      const stat = fs.statSync(dir);
      if (stat.mtimeMs < cutoff) {
        fs.rmSync(dir, { recursive: true, force: true });
      }
    } catch {
      // ignore cleanup error
    }
  }
}

export function initDirectLocalizerChunkSession(params: {
  onnxFilename: string;
  metaFilename: string;
  onnxSize: number;
  metaSize: number;
  confirmOverwrite?: string;
  modelsDir?: string;
  chunkRootDir?: string;
}): { uploadId: string; chunkSizeBytes: number } {
  const modelsDir = path.resolve(params.modelsDir || MODELS_DIR);
  const chunkRootDir = path.resolve(params.chunkRootDir || DIRECT_CHUNK_ROOT);
  sweepExpiredChunkSessions(chunkRootDir);

  normalizeAndValidateFilename(params.onnxFilename);
  normalizeAndValidateFilename(params.metaFilename);
  if (
    params.onnxFilename.trim() !== DIRECT_LOCALIZER_ONNX_FILENAME ||
    params.metaFilename.trim() !== DIRECT_LOCALIZER_META_FILENAME
  ) {
    throw new DirectUploadHttpError(
      400,
      'UNEXPECTED_FILENAME',
      `Only ${DIRECT_LOCALIZER_ONNX_FILENAME} and ${DIRECT_LOCALIZER_META_FILENAME} are allowed.`
    );
  }

  if (
    !Number.isInteger(params.onnxSize) ||
    params.onnxSize < MIN_LOCALIZER_ONNX_BYTES ||
    params.onnxSize > MAX_LOCALIZER_ONNX_BYTES
  ) {
    throw new DirectUploadHttpError(
      400,
      'INVALID_FILE_SIZE',
      `${DIRECT_LOCALIZER_ONNX_FILENAME} size (${params.onnxSize}) is outside the valid range (${MIN_LOCALIZER_ONNX_BYTES.toLocaleString()}–${MAX_LOCALIZER_ONNX_BYTES.toLocaleString()} bytes).`
    );
  }

  if (
    !Number.isInteger(params.metaSize) ||
    params.metaSize < MIN_LOCALIZER_META_BYTES ||
    params.metaSize > MAX_LOCALIZER_META_BYTES
  ) {
    throw new DirectUploadHttpError(
      400,
      'INVALID_FILE_SIZE',
      `${DIRECT_LOCALIZER_META_FILENAME} size (${params.metaSize}) is outside the valid range (${MIN_LOCALIZER_META_BYTES}–${MAX_LOCALIZER_META_BYTES.toLocaleString()} bytes).`
    );
  }

  const targetOnnxPath = resolveSafePath(modelsDir, DIRECT_LOCALIZER_ONNX_FILENAME);
  const targetMetaPath = resolveSafePath(modelsDir, DIRECT_LOCALIZER_META_FILENAME);
  const existingFiles: string[] = [];
  if (fs.existsSync(targetOnnxPath)) existingFiles.push(DIRECT_LOCALIZER_ONNX_FILENAME);
  if (fs.existsSync(targetMetaPath)) existingFiles.push(DIRECT_LOCALIZER_META_FILENAME);

  if (existingFiles.length > 0 && params.confirmOverwrite !== OVERWRITE_CONFIRMATION_VALUE) {
    throw new DirectUploadHttpError(
      409,
      'OVERWRITE_CONFIRMATION_REQUIRED',
      `Target file(s) already exist in models/: ${existingFiles.join(', ')}. Explicit authenticated replacement confirmation is required before overwriting.`,
      { existingFiles }
    );
  }

  const uploadId = crypto.randomBytes(16).toString('hex');
  const sessionDir = getChunkSessionDir(uploadId, chunkRootDir);
  fs.mkdirSync(sessionDir, { recursive: true });

  const manifest: DirectChunkSessionManifest = {
    uploadId,
    createdAtMs: Date.now(),
    modelsDir,
    onnxSize: params.onnxSize,
    metaSize: params.metaSize,
    receivedOnnxBytes: 0,
    nextChunkIndex: 0,
    receivedMeta: false,
  };
  fs.writeFileSync(path.join(sessionDir, 'session.json'), JSON.stringify(manifest), 'utf-8');
  fs.writeFileSync(path.join(sessionDir, 'onnx.part'), Buffer.alloc(0));

  return { uploadId, chunkSizeBytes: 1024 * 1024 };
}

export function appendDirectLocalizerChunk(params: {
  uploadId: string;
  kind: 'onnx' | 'meta';
  chunkIndex: number;
  buffer: Buffer;
  chunkRootDir?: string;
}): { receivedOnnxBytes: number; receivedMeta: boolean } {
  const chunkRootDir = path.resolve(params.chunkRootDir || DIRECT_CHUNK_ROOT);
  const sessionDir = getChunkSessionDir(params.uploadId, chunkRootDir);
  const manifestPath = path.join(sessionDir, 'session.json');
  if (!fs.existsSync(manifestPath)) {
    throw new DirectUploadHttpError(404, 'UPLOAD_SESSION_NOT_FOUND', 'Upload session expired or not found.');
  }

  if (!Buffer.isBuffer(params.buffer) || params.buffer.length === 0) {
    throw new DirectUploadHttpError(400, 'INCOMPLETE_UPLOAD', 'Uploaded chunk is empty.');
  }
  if (params.buffer.length > DIRECT_CHUNK_MAX_BYTES) {
    throw new DirectUploadHttpError(400, 'INVALID_FILE_SIZE', 'Uploaded chunk exceeds 2 MB limit.');
  }

  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8')) as DirectChunkSessionManifest;

  if (params.kind === 'meta') {
    if (params.buffer.length !== manifest.metaSize) {
      throw new DirectUploadHttpError(
        400,
        'INCOMPLETE_UPLOAD',
        `Metadata chunk size (${params.buffer.length} bytes) does not match declared size (${manifest.metaSize} bytes).`
      );
    }
    fs.writeFileSync(path.join(sessionDir, 'meta.part'), params.buffer);
    manifest.receivedMeta = true;
    fs.writeFileSync(manifestPath, JSON.stringify(manifest), 'utf-8');
    return { receivedOnnxBytes: manifest.receivedOnnxBytes, receivedMeta: true };
  }

  if (!Number.isInteger(params.chunkIndex) || params.chunkIndex !== manifest.nextChunkIndex) {
    throw new DirectUploadHttpError(
      400,
      'INVALID_CHUNK_SEQUENCE',
      `Unexpected chunk index ${params.chunkIndex}; expected ${manifest.nextChunkIndex}.`
    );
  }
  if (manifest.receivedOnnxBytes + params.buffer.length > manifest.onnxSize) {
    throw new DirectUploadHttpError(
      400,
      'INVALID_FILE_SIZE',
      'Uploaded ONNX chunks exceed declared ONNX file size.'
    );
  }

  fs.appendFileSync(path.join(sessionDir, 'onnx.part'), params.buffer);
  manifest.receivedOnnxBytes += params.buffer.length;
  manifest.nextChunkIndex += 1;
  fs.writeFileSync(manifestPath, JSON.stringify(manifest), 'utf-8');
  return { receivedOnnxBytes: manifest.receivedOnnxBytes, receivedMeta: manifest.receivedMeta };
}

export async function commitDirectLocalizerChunkSession(params: {
  uploadId: string;
  confirmOverwrite?: string;
  chunkRootDir?: string;
  validatePair: (modelPath: string, metadataPath: string) => Promise<DirectLocalizerStructure>;
  beforeActivate: () => Promise<void>;
  afterActivate: () => Promise<ModelMetadata[]>;
}) {
  const chunkRootDir = path.resolve(params.chunkRootDir || DIRECT_CHUNK_ROOT);
  const sessionDir = getChunkSessionDir(params.uploadId, chunkRootDir);
  const manifestPath = path.join(sessionDir, 'session.json');
  if (!fs.existsSync(manifestPath)) {
    throw new DirectUploadHttpError(404, 'UPLOAD_SESSION_NOT_FOUND', 'Upload session expired or not found.');
  }

  try {
    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8')) as DirectChunkSessionManifest;
    const onnxPartPath = path.join(sessionDir, 'onnx.part');
    const metaPartPath = path.join(sessionDir, 'meta.part');

    if (
      !manifest.receivedMeta ||
      !fs.existsSync(onnxPartPath) ||
      !fs.existsSync(metaPartPath) ||
      manifest.receivedOnnxBytes !== manifest.onnxSize
    ) {
      throw new DirectUploadHttpError(
        400,
        'INCOMPLETE_UPLOAD',
        `Incomplete chunked upload: received ${manifest.receivedOnnxBytes} / ${manifest.onnxSize} ONNX bytes (meta received: ${manifest.receivedMeta}).`
      );
    }

    return await processDirectLocalizerUpload({
      files: [
        {
          originalname: DIRECT_LOCALIZER_ONNX_FILENAME,
          path: onnxPartPath,
          size: fs.statSync(onnxPartPath).size,
        },
        {
          originalname: DIRECT_LOCALIZER_META_FILENAME,
          path: metaPartPath,
          size: fs.statSync(metaPartPath).size,
        },
      ],
      modelsDir: manifest.modelsDir,
      confirmOverwrite: params.confirmOverwrite,
      declaredOnnxSize: manifest.onnxSize,
      declaredMetaSize: manifest.metaSize,
      validatePair: params.validatePair,
      beforeActivate: params.beforeActivate,
      afterActivate: params.afterActivate,
    });
  } finally {
    if (fs.existsSync(sessionDir)) {
      try {
        fs.rmSync(sessionDir, { recursive: true, force: true });
      } catch {
        // ignore cleanup error
      }
    }
  }
}

export function abortDirectLocalizerChunkSession(
  uploadId: string,
  chunkRootDir = DIRECT_CHUNK_ROOT
): void {
  try {
    const sessionDir = getChunkSessionDir(uploadId, path.resolve(chunkRootDir));
    if (fs.existsSync(sessionDir)) {
      fs.rmSync(sessionDir, { recursive: true, force: true });
    }
  } catch {
    // ignore invalid/expired session cleanup
  }
}

