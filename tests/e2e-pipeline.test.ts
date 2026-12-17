import assert from 'node:assert/strict';
import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import sharp from 'sharp';

async function getAvailablePort(): Promise<number> {
  return await new Promise((resolve, reject) => {
    const server = net.createServer();
    server.unref();
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      server.close(() => resolve(port));
    });
  });
}

async function createPatternedFabricJpeg(options: {
  width?: number;
  height?: number;
  unevenShadow?: boolean;
  dark?: boolean;
  format?: 'jpeg' | 'png';
  seedOffset?: number;
}): Promise<Buffer> {
  const width = options.width ?? 640;
  const height = options.height ?? 480;
  const buf = Buffer.alloc(width * height * 3);
  const offset = options.seedOffset ?? 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 3;
      let val: number;
      if (options.dark) {
        val = 10;
      } else {
        const warp = ((x + offset) % 4 < 2 ? 22 : -22);
        const weft = ((y + offset) % 4 < 2 ? 18 : -18);
        const speckle = (((x * 13 + y * 7 + offset) % 11) - 5) * 2;
        val = 148 + warp + weft + speckle;
        if (options.unevenShadow && x < width * 0.45 && y < height * 0.5) {
          val = Math.round(val * 0.48);
        }
      }
      const clamped = Math.max(0, Math.min(255, val));
      buf[idx] = clamped;
      buf[idx + 1] = clamped;
      buf[idx + 2] = Math.max(0, clamped - 6);
    }
  }

  const pipeline = sharp(buf, { raw: { width, height, channels: 3 } });
  return options.format === 'png'
    ? await pipeline.png().toBuffer()
    : await pipeline.jpeg({ quality: 92 }).toBuffer();
}

async function waitForServer(baseUrl: string, proc: ChildProcess): Promise<void> {
  const deadline = Date.now() + 20_000;
  while (Date.now() < deadline) {
    if (proc.exitCode !== null) {
      throw new Error(`Test server exited early with code ${proc.exitCode}`);
    }
    try {
      const res = await fetch(`${baseUrl}/api/health`);
      if (res.ok) return;
    } catch {
      // retry until ready
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error('Timed out waiting for isolated E2E test server');
}

test('full E2E inspection lifecycle: health, models, upload, quality gate, enhancement, SSE, reanalyze, verification, and cleanup', async () => {
  const tempDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'loomsight-e2e-'));
  const port = await getAvailablePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const tsxBin = path.resolve(process.cwd(), 'node_modules', '.bin', 'tsx');
  const proc = spawn(tsxBin, ['server.ts'], {
    cwd: process.cwd(),
    env: {
      ...process.env,
      PORT: String(port),
      HOST: '127.0.0.1',
      LOOMSIGHT_DATA_DIR: tempDataDir,
      LOOMSIGHT_DISABLE_VITE: '1',
      NODE_ENV: 'development',
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });

  try {
    await waitForServer(baseUrl, proc);

    // 1. Health & Model inventory
    const healthRes = await fetch(`${baseUrl}/api/health`);
    assert.equal(healthRes.status, 200);
    const health = await healthRes.json();
    assert.equal(health.ok, true);
    assert.ok(health.loadedModels.includes('defect_classifier_cond.onnx'));
    assert.ok(health.loadedModels.includes('material_classifier.onnx'));

    const modelsRes = await fetch(`${baseUrl}/api/models`);
    assert.equal(modelsRes.status, 200);
    const modelsJson = await modelsRes.json();
    assert.equal(modelsJson.models.length, 3);
    const localizerSlot = modelsJson.models.find((m: { id: string }) => m.id === 'defect_localizer');
    assert.equal(localizerSlot.loaded, false);
    assert.equal(localizerSlot.fileStatus, 'Missing');

    // 2. Research & Dashboard endpoints
    const researchRes = await fetch(`${baseUrl}/api/research`);
    assert.equal(researchRes.status, 200);
    const research = await researchRes.json();
    assert.equal(research.available, true);
    assert.ok(Array.isArray(research.results));

    // 3. Create session
    const sessRes = await fetch(`${baseUrl}/api/sessions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: 'E2E Verification Session' }),
    });
    assert.equal(sessRes.status, 201);
    const createdSession = await sessRes.json();
    const sessionId = createdSession.id as string;

    // 4. Verify real ONNX models on real image sample
    const cleanImg = await createPatternedFabricJpeg({ format: 'jpeg', seedOffset: 1 });
    for (const modelId of ['defect_classifier_cond', 'material_classifier']) {
      const verifyForm = new FormData();
      verifyForm.append('modelId', modelId);
      verifyForm.append('image', new Blob([new Uint8Array(cleanImg)], { type: 'image/jpeg' }), 'clean.jpg');
      const vRes = await fetch(`${baseUrl}/api/models/verify`, {
        method: 'POST',
        body: verifyForm,
      });
      assert.equal(vRes.status, 200);
      const vJson = await vRes.json();
      assert.equal(vJson.accuracyStatus, 'Not Independently Evaluated');
      assert.ok(typeof vJson.predictionSummary === 'string');
    }

    // 5. Streaming inspection upload (good image)
    const sseForm = new FormData();
    sseForm.append('image', new Blob([new Uint8Array(cleanImg)], { type: 'image/jpeg' }), 'clean.jpg');
    sseForm.append('source', 'upload');
    const sseRes = await fetch(`${baseUrl}/api/sessions/${sessionId}/sections/inspect-stream`, {
      method: 'POST',
      body: sseForm,
    });
    assert.equal(sseRes.status, 200);
    const sseText = await sseRes.text();
    assert.ok(sseText.includes('event: completed'));
    const completedMatch = sseText.match(/event: completed\ndata: (.+)\n/);
    assert.ok(completedMatch);
    const completedPayload = JSON.parse(completedMatch![1]);
    const sec1 = completedPayload.section;
    assert.equal(sec1.status, 'Unsupported');
    assert.deepEqual(sec1.defectBoxes, []);
    assert.equal(sec1.annotatedImageUrl, null);
    assert.ok(sec1.originalImageUrl.includes('?v='));

    // Verify original uploaded file is fetchable with Cache-Control: no-store
    const imgFetch = await fetch(`${baseUrl}${sec1.originalImageUrl}`);
    assert.equal(imgFetch.status, 200);
    assert.equal(imgFetch.headers.get('cache-control'), 'no-store, must-revalidate');

    // 6. Duplicate detection blocks identical repeat capture when skipDuplicateCheck is not set
    const dupForm = new FormData();
    dupForm.append('image', new Blob([new Uint8Array(cleanImg)], { type: 'image/jpeg' }), 'clean_repeat.jpg');
    dupForm.append('source', 'webcam');
    const dupRes = await fetch(`${baseUrl}/api/sessions/${sessionId}/sections`, {
      method: 'POST',
      body: dupForm,
    });
    assert.equal(dupRes.status, 409);

    // 7. Minor quality warning -> illumination correction comparison preserves original
    const unevenImg = await createPatternedFabricJpeg({ unevenShadow: true, seedOffset: 7 });
    const warnForm = new FormData();
    warnForm.append('image', new Blob([new Uint8Array(unevenImg)], { type: 'image/jpeg' }), 'uneven.jpg');
    warnForm.append('source', 'upload');
    warnForm.append('skipDuplicateCheck', 'true');
    const warnRes = await fetch(`${baseUrl}/api/sessions/${sessionId}/sections`, {
      method: 'POST',
      body: warnForm,
    });
    assert.equal(warnRes.status, 422);
    const warnJson = await warnRes.json();
    assert.equal(warnJson.code, 'QUALITY_WARNING');

    const enhForm = new FormData();
    enhForm.append('image', new Blob([new Uint8Array(unevenImg)], { type: 'image/jpeg' }), 'uneven.jpg');
    enhForm.append('source', 'upload');
    enhForm.append('forceConfirm', 'true');
    enhForm.append('applyEnhancement', 'true');
    enhForm.append('skipDuplicateCheck', 'true');
    const enhRes = await fetch(`${baseUrl}/api/sessions/${sessionId}/sections`, {
      method: 'POST',
      body: enhForm,
    });
    assert.equal(enhRes.status, 201);
    const enhJson = await enhRes.json();
    assert.equal(enhJson.section.enhancementApplied, true);
    assert.ok(enhJson.section.enhancedImageUrl?.includes('_enhanced.png?v='));

    // 8. Severe quality failure blocked unless explicit severe override
    const darkImg = await createPatternedFabricJpeg({ dark: true });
    const severeForm = new FormData();
    severeForm.append('image', new Blob([new Uint8Array(darkImg)], { type: 'image/jpeg' }), 'dark.jpg');
    severeForm.append('forceConfirm', 'true');
    severeForm.append('skipDuplicateCheck', 'true');
    const blockedRes = await fetch(`${baseUrl}/api/sessions/${sessionId}/sections`, {
      method: 'POST',
      body: severeForm,
    });
    assert.equal(blockedRes.status, 422);
    const blockedJson = await blockedRes.json();
    assert.equal(blockedJson.code, 'QUALITY_FAILURE');

    const overrideForm = new FormData();
    overrideForm.append('image', new Blob([new Uint8Array(darkImg)], { type: 'image/jpeg' }), 'dark.jpg');
    overrideForm.append('forceConfirm', 'true');
    overrideForm.append('allowSevereOverride', 'true');
    overrideForm.append('skipDuplicateCheck', 'true');
    const overrideRes = await fetch(`${baseUrl}/api/sessions/${sessionId}/sections`, {
      method: 'POST',
      body: overrideForm,
    });
    assert.equal(overrideRes.status, 201);
    const secDark = (await overrideRes.json()).section;

    // 9. Reanalyze & Analyze-All succeed even when session contains severe-override section
    const reanalyzeRes = await fetch(
      `${baseUrl}/api/sessions/${sessionId}/sections/${secDark.id}/reanalyze`,
      { method: 'POST' }
    );
    assert.equal(reanalyzeRes.status, 200);

    const analyzeAllRes = await fetch(`${baseUrl}/api/sessions/${sessionId}/analyze-all`, {
      method: 'POST',
    });
    assert.equal(analyzeAllRes.status, 200);

    // 10. Replace section with PNG cleans up previous JPG & enhanced file
    const replacementPng = await createPatternedFabricJpeg({ format: 'png', seedOffset: 15 });
    const replaceForm = new FormData();
    replaceForm.append('image', new Blob([new Uint8Array(replacementPng)], { type: 'image/png' }), 'replaced.png');
    replaceForm.append('replaceSectionId', enhJson.section.id);
    replaceForm.append('forceConfirm', 'true');
    replaceForm.append('skipDuplicateCheck', 'true');
    const replaceRes = await fetch(`${baseUrl}/api/sessions/${sessionId}/sections`, {
      method: 'POST',
      body: replaceForm,
    });
    assert.equal(replaceRes.status, 201);
    const replacedJson = await replaceRes.json();
    assert.ok(replacedJson.section.originalImageUrl.includes('.png?v='));
    assert.equal(replacedJson.section.enhancedImageUrl, null);
    assert.equal(
      fs.existsSync(path.join(tempDataDir, 'uploads', `${enhJson.section.id}.jpg`)),
      false
    );
    assert.equal(
      fs.existsSync(path.join(tempDataDir, 'uploads', `${enhJson.section.id}_enhanced.png`)),
      false
    );

    // 11. Verification PATCH & Section/Session Delete cleanup
    const verRes = await fetch(
      `${baseUrl}/api/sessions/${sessionId}/sections/${sec1.id}/verification`,
      {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          groundTruth: 'defect_free',
          boxVerdicts: [],
          missedDefects: 0,
          notes: 'Clean synthetic sample verified',
        }),
      }
    );
    assert.equal(verRes.status, 200);

    const delSecRes = await fetch(`${baseUrl}/api/sessions/${sessionId}/sections/${sec1.id}`, {
      method: 'DELETE',
    });
    assert.equal(delSecRes.status, 200);
    assert.equal(
      fs.existsSync(path.join(tempDataDir, 'uploads', `${sec1.id}.jpg`)),
      false
    );

    const delSessRes = await fetch(`${baseUrl}/api/sessions/${sessionId}`, { method: 'DELETE' });
    assert.equal(delSessRes.status, 200);
  } finally {
    proc.kill('SIGTERM');
    await new Promise((resolve) => proc.once('exit', resolve));
    fs.rmSync(tempDataDir, { recursive: true, force: true });
  }
});
