import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  DIRECT_LOCALIZER_META_FILENAME,
  DIRECT_LOCALIZER_ONNX_FILENAME,
  DirectUploadHttpError,
  EXPECTED_LOCALIZER_META_BYTES,
  EXPECTED_LOCALIZER_ONNX_BYTES,
  MAX_LOCALIZER_ONNX_BYTES,
  MIN_LOCALIZER_ONNX_BYTES,
  OVERWRITE_CONFIRMATION_VALUE,
  appendDirectLocalizerChunk,
  commitDirectLocalizerChunkSession,
  initDirectLocalizerChunkSession,
  processDirectLocalizerUpload,
  type DirectLocalizerStructure,
  verifyConfiguredAdminToken,
} from '../server/directLocalizerUpload.ts';
import { validateDirectLocalizerFiles } from '../server/onnxEngine.ts';
import type { ModelMetadata } from '../src/types/inspection.ts';

function createTempWorkspace(): {
  root: string;
  staging: string;
  modelsDir: string;
  cleanup: () => void;
} {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'loomsight-direct-upload-test-'));
  const staging = path.join(root, 'staging');
  const modelsDir = path.join(root, 'models');
  fs.mkdirSync(staging, { recursive: true });
  fs.mkdirSync(modelsDir, { recursive: true });
  return {
    root,
    staging,
    modelsDir,
    cleanup: () => {
      fs.rmSync(root, { recursive: true, force: true });
    },
  };
}

function makeFakeValidMetaBytes(targetSize = EXPECTED_LOCALIZER_META_BYTES): Buffer {
  const base = {
    architecture: 'YOLOv8n',
    classes: ['broken_end', 'hole', 'oil_spot'],
    inputSize: [320, 320],
    confidenceThreshold: 0.35,
  };
  let raw = JSON.stringify(base, null, 2);
  if (raw.length < targetSize) {
    raw += ' '.repeat(targetSize - raw.length);
  }
  return Buffer.from(raw, 'utf-8');
}

function makeMockStructure(): DirectLocalizerStructure {
  return {
    architecture: 'YOLOv8n',
    parameterCount: 3006233,
    inputName: 'images',
    inputDimensions: [1, 3, 320, 320],
    inputLayout: 'NCHW',
    outputNames: ['output0'],
    outputDimensions: { output0: [1, 7, 2100] },
    classMapping: [
      { id: 0, name: 'broken_end' },
      { id: 1, name: 'hole' },
      { id: 2, name: 'oil_spot' },
    ],
    preprocessingRequirements: 'RGB 320x320 letterbox',
  };
}

function makeMockModelMetadata(sizeBytes: number): ModelMetadata[] {
  return [
    {
      id: 'defect_localizer',
      filename: DIRECT_LOCALIZER_ONNX_FILENAME,
      title: 'Defect Localizer',
      purpose: 'Defect Localization (YOLOv8n)',
      architecture: 'YOLOv8n',
      format: 'ONNX',
      location: 'models/defect_localizer_finetuned.onnx',
      exists: true,
      loaded: true,
      fileStatus: 'Found',
      loadStatus: 'Loaded',
      structuralStatus: 'Verified',
      realInferenceStatus: 'Not Tested',
      accuracyStatus: 'Not Independently Evaluated',
      sizeBytes,
      parameterCount: 3006233,
      inputDimensions: [1, 3, 320, 320],
      inputName: 'images',
      inputLayout: 'NCHW',
      outputNames: ['output0'],
      outputDimensions: { output0: [1, 7, 2100] },
      preprocessingRequirements: 'RGB 320x320 letterbox',
      classMapping: [
        { id: 0, name: 'broken_end' },
        { id: 1, name: 'hole' },
        { id: 2, name: 'oil_spot' },
      ],
      expectedClasses: ['broken_end', 'hole', 'oil_spot'],
      supportedClasses: ['broken_end', 'hole', 'oil_spot'],
      trainingStatus: 'Trained & Exported',
      validationStatus: 'Structurally Verified',
      integrationStatus: 'Loaded; structure verified, accuracy not evaluated',
      lastInferenceStatus: 'Not Run',
      lastInferenceAt: null,
      lastError: null,
      requirements: [],
      loadError: null,
    },
  ];
}

test('admin token verification enforces configured token and rejects invalid/missing auth', () => {
  const unconfigured = verifyConfiguredAdminToken(undefined, 'Bearer anything');
  assert.equal(unconfigured.ok, false);
  if (!unconfigured.ok) {
    assert.equal(unconfigured.status, 403);
    assert.equal(unconfigured.code, 'ADMIN_TOKEN_NOT_CONFIGURED');
  }

  const whitespaceSecret = verifyConfiguredAdminToken('   ', 'Bearer anything');
  assert.equal(whitespaceSecret.ok, false);
  if (!whitespaceSecret.ok) {
    assert.equal(whitespaceSecret.code, 'ADMIN_TOKEN_NOT_CONFIGURED');
  }

  const missingHeader = verifyConfiguredAdminToken('super-secret-token', undefined);
  assert.equal(missingHeader.ok, false);
  if (!missingHeader.ok) {
    assert.equal(missingHeader.status, 403);
    assert.equal(missingHeader.code, 'INVALID_ADMIN_TOKEN');
  }

  const wrongScheme = verifyConfiguredAdminToken(
    'super-secret-token',
    'Basic super-secret-token'
  );
  assert.equal(wrongScheme.ok, false);

  const wrongToken = verifyConfiguredAdminToken(
    'super-secret-token',
    'Bearer wrong-secret-token'
  );
  assert.equal(wrongToken.ok, false);
  if (!wrongToken.ok) {
    assert.equal(wrongToken.status, 403);
    assert.equal(wrongToken.code, 'INVALID_ADMIN_TOKEN');
  }

  const valid = verifyConfiguredAdminToken(
    'super-secret-token',
    'Bearer super-secret-token'
  );
  assert.deepEqual(valid, { ok: true });
});

test('rejects invalid filenames, path traversal, and unexpected extra files', async () => {
  const ws = createTempWorkspace();
  try {
    const validMetaPath = path.join(ws.staging, 'meta.json');
    const validOnnxPath = path.join(ws.staging, 'model.onnx');
    fs.writeFileSync(validMetaPath, makeFakeValidMetaBytes());
    fs.writeFileSync(validOnnxPath, Buffer.alloc(MIN_LOCALIZER_ONNX_BYTES + 10));

    // Path traversal filename
    await assert.rejects(
      processDirectLocalizerUpload({
        files: [
          {
            originalname: `../${DIRECT_LOCALIZER_ONNX_FILENAME}`,
            path: validOnnxPath,
            size: fs.statSync(validOnnxPath).size,
          },
          {
            originalname: DIRECT_LOCALIZER_META_FILENAME,
            path: validMetaPath,
            size: fs.statSync(validMetaPath).size,
          },
        ],
        modelsDir: ws.modelsDir,
        validatePair: async () => makeMockStructure(),
        beforeActivate: async () => {},
        afterActivate: async () => makeMockModelMetadata(MIN_LOCALIZER_ONNX_BYTES + 10),
      }),
      (err: unknown) =>
        err instanceof DirectUploadHttpError &&
        err.status === 400 &&
        err.code === 'INVALID_FILENAME'
    );

    // Unexpected filename
    await assert.rejects(
      processDirectLocalizerUpload({
        files: [
          {
            originalname: 'defect_localizer.onnx',
            path: validOnnxPath,
            size: fs.statSync(validOnnxPath).size,
          },
          {
            originalname: DIRECT_LOCALIZER_META_FILENAME,
            path: validMetaPath,
            size: fs.statSync(validMetaPath).size,
          },
        ],
        modelsDir: ws.modelsDir,
        validatePair: async () => makeMockStructure(),
        beforeActivate: async () => {},
        afterActivate: async () => makeMockModelMetadata(MIN_LOCALIZER_ONNX_BYTES + 10),
      }),
      (err: unknown) =>
        err instanceof DirectUploadHttpError &&
        err.status === 400 &&
        err.code === 'UNEXPECTED_FILENAME'
    );

    // Too many files (> 2)
    await assert.rejects(
      processDirectLocalizerUpload({
        files: [
          {
            originalname: DIRECT_LOCALIZER_ONNX_FILENAME,
            path: validOnnxPath,
            size: 100,
          },
          {
            originalname: DIRECT_LOCALIZER_META_FILENAME,
            path: validMetaPath,
            size: 100,
          },
          {
            originalname: 'extra.txt',
            path: validMetaPath,
            size: 10,
          },
        ],
        modelsDir: ws.modelsDir,
        validatePair: async () => makeMockStructure(),
        beforeActivate: async () => {},
        afterActivate: async () => [],
      }),
      (err: unknown) =>
        err instanceof DirectUploadHttpError &&
        err.status === 400 &&
        err.code === 'TOO_MANY_FILES'
    );

    assert.deepEqual(fs.readdirSync(ws.modelsDir), []);
  } finally {
    ws.cleanup();
  }
});

test('enforces file-size limits and rejects incomplete or truncated uploads', async () => {
  const ws = createTempWorkspace();
  try {
    const validMetaPath = path.join(ws.staging, 'meta.json');
    const tinyOnnxPath = path.join(ws.staging, 'tiny.onnx');
    const validOnnxPath = path.join(ws.staging, 'valid.onnx');
    const tinyMetaPath = path.join(ws.staging, 'tiny.meta.json');

    fs.writeFileSync(validMetaPath, makeFakeValidMetaBytes());
    fs.writeFileSync(tinyOnnxPath, Buffer.alloc(512));
    fs.writeFileSync(validOnnxPath, Buffer.alloc(MIN_LOCALIZER_ONNX_BYTES + 128));
    fs.writeFileSync(tinyMetaPath, Buffer.from('{}'));

    // Missing metadata file (single-file incomplete upload)
    await assert.rejects(
      processDirectLocalizerUpload({
        files: [
          {
            originalname: DIRECT_LOCALIZER_ONNX_FILENAME,
            path: validOnnxPath,
            size: fs.statSync(validOnnxPath).size,
          },
        ],
        modelsDir: ws.modelsDir,
        validatePair: async () => makeMockStructure(),
        beforeActivate: async () => {},
        afterActivate: async () => [],
      }),
      (err: unknown) =>
        err instanceof DirectUploadHttpError &&
        err.status === 400 &&
        err.code === 'INCOMPLETE_UPLOAD'
    );

    // Undersized / truncated ONNX (< MIN_LOCALIZER_ONNX_BYTES)
    await assert.rejects(
      processDirectLocalizerUpload({
        files: [
          {
            originalname: DIRECT_LOCALIZER_ONNX_FILENAME,
            path: tinyOnnxPath,
            size: 512,
          },
          {
            originalname: DIRECT_LOCALIZER_META_FILENAME,
            path: validMetaPath,
            size: EXPECTED_LOCALIZER_META_BYTES,
          },
        ],
        modelsDir: ws.modelsDir,
        validatePair: async () => makeMockStructure(),
        beforeActivate: async () => {},
        afterActivate: async () => [],
      }),
      (err: unknown) =>
        err instanceof DirectUploadHttpError &&
        err.status === 400 &&
        err.code === 'INVALID_FILE_SIZE'
    );

    // Oversized ONNX (> MAX_LOCALIZER_ONNX_BYTES) using sparse file
    const oversizedOnnxPath = path.join(ws.staging, 'oversized.onnx');
    const fd = fs.openSync(oversizedOnnxPath, 'w');
    fs.ftruncateSync(fd, MAX_LOCALIZER_ONNX_BYTES + 1024);
    fs.closeSync(fd);
    await assert.rejects(
      processDirectLocalizerUpload({
        files: [
          {
            originalname: DIRECT_LOCALIZER_ONNX_FILENAME,
            path: oversizedOnnxPath,
            size: MAX_LOCALIZER_ONNX_BYTES + 1024,
          },
          {
            originalname: DIRECT_LOCALIZER_META_FILENAME,
            path: validMetaPath,
            size: EXPECTED_LOCALIZER_META_BYTES,
          },
        ],
        modelsDir: ws.modelsDir,
        validatePair: async () => makeMockStructure(),
        beforeActivate: async () => {},
        afterActivate: async () => [],
      }),
      (err: unknown) =>
        err instanceof DirectUploadHttpError &&
        err.status === 400 &&
        err.code === 'INVALID_FILE_SIZE'
    );

    // Undersized metadata (< 50 bytes)
    await assert.rejects(
      processDirectLocalizerUpload({
        files: [
          {
            originalname: DIRECT_LOCALIZER_ONNX_FILENAME,
            path: validOnnxPath,
            size: fs.statSync(validOnnxPath).size,
          },
          {
            originalname: DIRECT_LOCALIZER_META_FILENAME,
            path: tinyMetaPath,
            size: 2,
          },
        ],
        modelsDir: ws.modelsDir,
        validatePair: async () => makeMockStructure(),
        beforeActivate: async () => {},
        afterActivate: async () => [],
      }),
      (err: unknown) =>
        err instanceof DirectUploadHttpError &&
        err.status === 400 &&
        err.code === 'INVALID_FILE_SIZE'
    );

    // Partial/truncated upload where client declared size does not match received bytes
    await assert.rejects(
      processDirectLocalizerUpload({
        files: [
          {
            originalname: DIRECT_LOCALIZER_ONNX_FILENAME,
            path: validOnnxPath,
            size: fs.statSync(validOnnxPath).size,
          },
          {
            originalname: DIRECT_LOCALIZER_META_FILENAME,
            path: validMetaPath,
            size: EXPECTED_LOCALIZER_META_BYTES,
          },
        ],
        modelsDir: ws.modelsDir,
        declaredOnnxSize: EXPECTED_LOCALIZER_ONNX_BYTES,
        declaredMetaSize: EXPECTED_LOCALIZER_META_BYTES,
        validatePair: async () => makeMockStructure(),
        beforeActivate: async () => {},
        afterActivate: async () => [],
      }),
      (err: unknown) =>
        err instanceof DirectUploadHttpError &&
        err.status === 400 &&
        err.code === 'INCOMPLETE_UPLOAD'
    );

    assert.deepEqual(fs.readdirSync(ws.modelsDir), []);
  } finally {
    ws.cleanup();
  }
});

test('enforces explicit overwrite protection, atomic staging, structural validation, and sibling preservation', async () => {
  const ws = createTempWorkspace();
  try {
    const existingMetaContent = '{"classes":["broken_end","hole","oil_spot"],"note":"existing"}\n';
    const targetMetaPath = path.join(ws.modelsDir, DIRECT_LOCALIZER_META_FILENAME);
    const siblingModelPath = path.join(ws.modelsDir, 'material_classifier.onnx');
    fs.writeFileSync(targetMetaPath, existingMetaContent, 'utf-8');
    fs.writeFileSync(siblingModelPath, 'sibling-model-bytes', 'utf-8');

    const newMetaPath = path.join(ws.staging, DIRECT_LOCALIZER_META_FILENAME);
    const newOnnxPath = path.join(ws.staging, DIRECT_LOCALIZER_ONNX_FILENAME);
    fs.writeFileSync(newMetaPath, makeFakeValidMetaBytes(EXPECTED_LOCALIZER_META_BYTES));
    // Sparse file of exact expected ONNX byte count (12,622,233 bytes)
    const fd = fs.openSync(newOnnxPath, 'w');
    fs.ftruncateSync(fd, EXPECTED_LOCALIZER_ONNX_BYTES);
    fs.closeSync(fd);

    // 1. Rejects without explicit replacement confirmation
    await assert.rejects(
      processDirectLocalizerUpload({
        files: [
          {
            originalname: DIRECT_LOCALIZER_ONNX_FILENAME,
            path: newOnnxPath,
            size: EXPECTED_LOCALIZER_ONNX_BYTES,
          },
          {
            originalname: DIRECT_LOCALIZER_META_FILENAME,
            path: newMetaPath,
            size: EXPECTED_LOCALIZER_META_BYTES,
          },
        ],
        modelsDir: ws.modelsDir,
        validatePair: async () => makeMockStructure(),
        beforeActivate: async () => {},
        afterActivate: async () => makeMockModelMetadata(EXPECTED_LOCALIZER_ONNX_BYTES),
      }),
      (err: unknown) =>
        err instanceof DirectUploadHttpError &&
        err.status === 409 &&
        err.code === 'OVERWRITE_CONFIRMATION_REQUIRED'
    );
    assert.equal(fs.readFileSync(targetMetaPath, 'utf-8'), existingMetaContent);

    // 2. Rejects wrong confirmation token and still preserves original file
    await assert.rejects(
      processDirectLocalizerUpload({
        files: [
          {
            originalname: DIRECT_LOCALIZER_ONNX_FILENAME,
            path: newOnnxPath,
            size: EXPECTED_LOCALIZER_ONNX_BYTES,
          },
          {
            originalname: DIRECT_LOCALIZER_META_FILENAME,
            path: newMetaPath,
            size: EXPECTED_LOCALIZER_META_BYTES,
          },
        ],
        modelsDir: ws.modelsDir,
        confirmOverwrite: 'YES',
        validatePair: async () => makeMockStructure(),
        beforeActivate: async () => {},
        afterActivate: async () => makeMockModelMetadata(EXPECTED_LOCALIZER_ONNX_BYTES),
      }),
      (err: unknown) =>
        err instanceof DirectUploadHttpError &&
        err.status === 409 &&
        err.code === 'OVERWRITE_CONFIRMATION_REQUIRED'
    );
    assert.equal(fs.readFileSync(targetMetaPath, 'utf-8'), existingMetaContent);

    // 3. Rejects invalid ONNX/metadata structure before activation & cleans up temp files
    await assert.rejects(
      processDirectLocalizerUpload({
        files: [
          {
            originalname: DIRECT_LOCALIZER_ONNX_FILENAME,
            path: newOnnxPath,
            size: EXPECTED_LOCALIZER_ONNX_BYTES,
          },
          {
            originalname: DIRECT_LOCALIZER_META_FILENAME,
            path: newMetaPath,
            size: EXPECTED_LOCALIZER_META_BYTES,
          },
        ],
        modelsDir: ws.modelsDir,
        confirmOverwrite: OVERWRITE_CONFIRMATION_VALUE,
        validatePair: validateDirectLocalizerFiles,
        beforeActivate: async () => {
          throw new Error('beforeActivate must not be called on invalid files');
        },
        afterActivate: async () => makeMockModelMetadata(EXPECTED_LOCALIZER_ONNX_BYTES),
      }),
      (err: unknown) =>
        err instanceof DirectUploadHttpError &&
        err.status === 400 &&
        err.code === 'MODEL_VALIDATION_FAILED'
    );
    assert.equal(fs.readFileSync(targetMetaPath, 'utf-8'), existingMetaContent);
    assert.equal(
      fs.existsSync(path.join(ws.modelsDir, DIRECT_LOCALIZER_ONNX_FILENAME)),
      false
    );
    assert.deepEqual(
      fs.readdirSync(ws.modelsDir).filter((name) => name.startsWith('.tmp-')),
      []
    );

    // 4. Succeeds with explicit overwrite confirmation and verified pair
    let beforeCalled = false;
    let afterCalled = false;
    const result = await processDirectLocalizerUpload({
      files: [
        {
          originalname: DIRECT_LOCALIZER_ONNX_FILENAME,
          path: newOnnxPath,
          size: EXPECTED_LOCALIZER_ONNX_BYTES,
        },
        {
          originalname: DIRECT_LOCALIZER_META_FILENAME,
          path: newMetaPath,
          size: EXPECTED_LOCALIZER_META_BYTES,
        },
      ],
      modelsDir: ws.modelsDir,
      confirmOverwrite: OVERWRITE_CONFIRMATION_VALUE,
      declaredOnnxSize: EXPECTED_LOCALIZER_ONNX_BYTES,
      declaredMetaSize: EXPECTED_LOCALIZER_META_BYTES,
      validatePair: async (stagedOnnx, stagedMeta) => {
        assert.ok(path.basename(stagedOnnx).startsWith('.tmp-'));
        assert.ok(path.basename(stagedMeta).startsWith('.tmp-'));
        // Existing active metadata is untouched while validation runs
        assert.equal(fs.readFileSync(targetMetaPath, 'utf-8'), existingMetaContent);
        return makeMockStructure();
      },
      beforeActivate: async () => {
        beforeCalled = true;
      },
      afterActivate: async () => {
        afterCalled = true;
        return makeMockModelMetadata(EXPECTED_LOCALIZER_ONNX_BYTES);
      },
    });

    assert.equal(result.ok, true);
    assert.equal(beforeCalled, true);
    assert.equal(afterCalled, true);
    assert.deepEqual(result.replacedExistingFiles, [DIRECT_LOCALIZER_META_FILENAME]);
    assert.equal(result.files.onnx.sizeBytes, EXPECTED_LOCALIZER_ONNX_BYTES);
    assert.equal(result.files.onnx.matchesExpectedSize, true);
    assert.equal(result.files.metadata.sizeBytes, EXPECTED_LOCALIZER_META_BYTES);
    assert.equal(result.files.metadata.matchesExpectedSize, true);
    assert.equal(
      fs.statSync(path.join(ws.modelsDir, DIRECT_LOCALIZER_ONNX_FILENAME)).size,
      EXPECTED_LOCALIZER_ONNX_BYTES
    );
    assert.equal(
      fs.statSync(targetMetaPath).size,
      EXPECTED_LOCALIZER_META_BYTES
    );
    assert.equal(fs.readFileSync(siblingModelPath, 'utf-8'), 'sibling-model-bytes');
    assert.deepEqual(
      fs.readdirSync(ws.modelsDir).filter((name) => name.startsWith('.tmp-')),
      []
    );
  } finally {
    ws.cleanup();
  }
});

test('validateDirectLocalizerFiles rejects wrong class order before touching ONNX runtime', async () => {
  const ws = createTempWorkspace();
  try {
    const badMetaPath = path.join(ws.staging, 'bad_order.meta.json');
    const dummyOnnxPath = path.join(ws.staging, 'dummy.onnx');
    fs.writeFileSync(
      badMetaPath,
      JSON.stringify({
        architecture: 'YOLOv8n',
        classes: ['hole', 'broken_end', 'oil_spot'],
        inputSize: [320, 320],
      })
    );
    fs.writeFileSync(dummyOnnxPath, Buffer.from('not-an-onnx-model'));

    await assert.rejects(
      validateDirectLocalizerFiles(dummyOnnxPath, badMetaPath),
      /Invalid class order/
    );
  } finally {
    ws.cleanup();
  }
});

test('chunked direct localizer upload enforces overwrite confirmation, chunk sequence, completeness, and atomic activation', async () => {
  const ws = createTempWorkspace();
  const chunkRoot = path.join(ws.root, 'chunks');
  try {
    const existingMetaPath = path.join(ws.modelsDir, DIRECT_LOCALIZER_META_FILENAME);
    fs.writeFileSync(existingMetaPath, '{"existing":true}', 'utf-8');

    const totalOnnx = MIN_LOCALIZER_ONNX_BYTES + 2500;
    const metaBuf = makeFakeValidMetaBytes(EXPECTED_LOCALIZER_META_BYTES);

    // 1. Overwrite check blocked upfront during init
    assert.throws(
      () =>
        initDirectLocalizerChunkSession({
          onnxFilename: DIRECT_LOCALIZER_ONNX_FILENAME,
          metaFilename: DIRECT_LOCALIZER_META_FILENAME,
          onnxSize: totalOnnx,
          metaSize: metaBuf.length,
          modelsDir: ws.modelsDir,
          chunkRootDir: chunkRoot,
        }),
      (err: unknown) =>
        err instanceof DirectUploadHttpError &&
        err.status === 409 &&
        err.code === 'OVERWRITE_CONFIRMATION_REQUIRED'
    );

    // 2. Incomplete commit rejected cleanly
    const incompleteInit = initDirectLocalizerChunkSession({
      onnxFilename: DIRECT_LOCALIZER_ONNX_FILENAME,
      metaFilename: DIRECT_LOCALIZER_META_FILENAME,
      onnxSize: totalOnnx,
      metaSize: metaBuf.length,
      confirmOverwrite: OVERWRITE_CONFIRMATION_VALUE,
      modelsDir: ws.modelsDir,
      chunkRootDir: chunkRoot,
    });
    appendDirectLocalizerChunk({
      uploadId: incompleteInit.uploadId,
      kind: 'meta',
      chunkIndex: 0,
      buffer: metaBuf,
      chunkRootDir: chunkRoot,
    });
    appendDirectLocalizerChunk({
      uploadId: incompleteInit.uploadId,
      kind: 'onnx',
      chunkIndex: 0,
      buffer: Buffer.alloc(500_000, 1),
      chunkRootDir: chunkRoot,
    });
    await assert.rejects(
      commitDirectLocalizerChunkSession({
        uploadId: incompleteInit.uploadId,
        confirmOverwrite: OVERWRITE_CONFIRMATION_VALUE,
        chunkRootDir: chunkRoot,
        validatePair: async () => makeMockStructure(),
        beforeActivate: async () => {},
        afterActivate: async () => makeMockModelMetadata(totalOnnx),
      }),
      (err: unknown) =>
        err instanceof DirectUploadHttpError &&
        err.status === 400 &&
        err.code === 'INCOMPLETE_UPLOAD'
    );
    assert.equal(fs.readFileSync(existingMetaPath, 'utf-8'), '{"existing":true}');

    // 3. Full chunked upload succeeds atomically and cleans up chunk directory
    const fullInit = initDirectLocalizerChunkSession({
      onnxFilename: DIRECT_LOCALIZER_ONNX_FILENAME,
      metaFilename: DIRECT_LOCALIZER_META_FILENAME,
      onnxSize: totalOnnx,
      metaSize: metaBuf.length,
      confirmOverwrite: OVERWRITE_CONFIRMATION_VALUE,
      modelsDir: ws.modelsDir,
      chunkRootDir: chunkRoot,
    });
    appendDirectLocalizerChunk({
      uploadId: fullInit.uploadId,
      kind: 'meta',
      chunkIndex: 0,
      buffer: metaBuf,
      chunkRootDir: chunkRoot,
    });
    // Out-of-order chunk rejected without corrupting stream
    assert.throws(
      () =>
        appendDirectLocalizerChunk({
          uploadId: fullInit.uploadId,
          kind: 'onnx',
          chunkIndex: 1,
          buffer: Buffer.alloc(1024, 2),
          chunkRootDir: chunkRoot,
        }),
      (err: unknown) =>
        err instanceof DirectUploadHttpError && err.code === 'INVALID_CHUNK_SEQUENCE'
    );
    const half = Math.floor(totalOnnx / 2);
    appendDirectLocalizerChunk({
      uploadId: fullInit.uploadId,
      kind: 'onnx',
      chunkIndex: 0,
      buffer: Buffer.alloc(half, 3),
      chunkRootDir: chunkRoot,
    });
    appendDirectLocalizerChunk({
      uploadId: fullInit.uploadId,
      kind: 'onnx',
      chunkIndex: 1,
      buffer: Buffer.alloc(totalOnnx - half, 4),
      chunkRootDir: chunkRoot,
    });

    const result = await commitDirectLocalizerChunkSession({
      uploadId: fullInit.uploadId,
      confirmOverwrite: OVERWRITE_CONFIRMATION_VALUE,
      chunkRootDir: chunkRoot,
      validatePair: async () => makeMockStructure(),
      beforeActivate: async () => {},
      afterActivate: async () => makeMockModelMetadata(totalOnnx),
    });

    assert.equal(result.ok, true);
    assert.equal(result.files.onnx.sizeBytes, totalOnnx);
    assert.equal(result.files.metadata.sizeBytes, EXPECTED_LOCALIZER_META_BYTES);
    assert.equal(
      fs.statSync(path.join(ws.modelsDir, DIRECT_LOCALIZER_ONNX_FILENAME)).size,
      totalOnnx
    );
    assert.equal(fs.existsSync(path.join(chunkRoot, fullInit.uploadId)), false);
  } finally {
    ws.cleanup();
  }
});

