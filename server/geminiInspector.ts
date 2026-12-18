import fs from 'fs';
import { GoogleGenAI } from '@google/genai';
import sharp from 'sharp';
import type {
  SectionRecord,
  VisualDefectLabel,
  VisualInspectionFinding,
  VisualInspectionResult,
} from '../src/types/inspection.ts';
import { validateImageMagicBytes } from './imageAnalyzer.ts';
import { UPLOADS_DIR, resolveSafePath } from './storage.ts';

// Try the faster model first. Hydrogen is the fallback.
const GEMINI_VISION_MODELS = [
  'gemini-3.5-flash-lite',
  'gemini-4-hydrogen',
] as const;

// Maximum time allowed for each Gemini request.
const GEMINI_REQUEST_TIMEOUT_MS = 45_000;

let cachedAiClient: GoogleGenAI | null = null;

function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim();

  if (!apiKey) {
    throw new Error(
      'GEMINI_API_KEY is not configured on the server. Visual AI defect markup is unavailable.'
    );
  }

  if (!cachedAiClient) {
    cachedAiClient = new GoogleGenAI({
      apiKey,
      httpOptions: {
        timeout: GEMINI_REQUEST_TIMEOUT_MS,
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });
  }

  return cachedAiClient;
}

function isRetryableCapacityError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;

  const e = err as {
    statusCode?: number;
    status?: number;
    message?: string;
    cause?: {
      statusCode?: number;
    };
  };

  const code = e.statusCode ?? e.status ?? e.cause?.statusCode;

  if (
    code === 408 ||
    code === 429 ||
    code === 502 ||
    code === 503 ||
    code === 504
  ) {
    return true;
  }

  const msg = String(e.message || '').toLowerCase();

  return (
    msg.includes('503') ||
    msg.includes('service unavailable') ||
    msg.includes('high demand') ||
    msg.includes('rate limit') ||
    msg.includes('timeout') ||
    msg.includes('timed out') ||
    msg.includes('abort') ||
    msg.includes('econnreset') ||
    msg.includes('fetch failed')
  );
}

export function normalizeVisualDefectLabel(
  raw: string
): VisualDefectLabel | null {
  const s = raw.trim().toLowerCase().replace(/[\s-]+/g, '_');

  if (
    s === 'oil_spot' ||
    s === 'oilspot' ||
    s === 'oil_stain' ||
    s === 'oil' ||
    s === 'grease'
  ) {
    return 'oil_spot';
  }

  if (
    s === 'stain' ||
    s === 'stains' ||
    s === 'dirt_stain' ||
    s === 'dye_stain' ||
    s === 'spot'
  ) {
    return 'stain';
  }

  if (
    s === 'hole' ||
    s === 'holes' ||
    s === 'tear' ||
    s === 'puncture'
  ) {
    return 'hole';
  }

  if (
    s === 'broken_end' ||
    s === 'broken_thread' ||
    s === 'broken_threads' ||
    s === 'broken_yarn' ||
    s === 'snag' ||
    s === 'fray'
  ) {
    return 'broken_end';
  }

  return null;
}

export function formatVisualDefectDisplayName(
  label: VisualDefectLabel
): string {
  switch (label) {
    case 'oil_spot':
      return 'Oil Spot';

    case 'stain':
      return 'Stain';

    case 'hole':
      return 'Hole';

    case 'broken_end':
      return 'Broken Thread';
  }
}

function getStrokeColorForLabel(label: VisualDefectLabel): string {
  switch (label) {
    case 'oil_spot':
      return '#EA580C';

    case 'stain':
      return '#9333EA';

    case 'hole':
      return '#DC2626';

    case 'broken_end':
      return '#0284C7';
  }
}

interface RawGeminiFinding {
  label?: unknown;
  confidence?: unknown;
  ymin?: unknown;
  xmin?: unknown;
  ymax?: unknown;
  xmax?: unknown;
  reason?: unknown;
}

interface RawGeminiPayload {
  findings?: unknown;
  materialAssessment?: unknown;
  summary?: unknown;
  modelDiagnosticNote?: unknown;
}

export function parseVisualInspectionJson(rawText: string): {
  findings: VisualInspectionFinding[];
  materialAssessment: string | null;
  summary: string;
  modelDiagnosticNote: string;
} {
  let cleaned = rawText.trim();

  if (cleaned.startsWith('```')) {
    cleaned = cleaned
      .replace(/^```(?:json)?\s*/i, '')
      .replace(/```$/i, '')
      .trim();
  }

  const parsed = JSON.parse(cleaned) as RawGeminiPayload;

  const rawFindings = Array.isArray(parsed.findings)
    ? (parsed.findings as RawGeminiFinding[])
    : [];

  const findings: VisualInspectionFinding[] = [];

  for (const item of rawFindings) {
    if (!item || typeof item.label !== 'string') continue;

    const label = normalizeVisualDefectLabel(item.label);

    if (!label) continue;

    const ymin = Number(item.ymin);
    const xmin = Number(item.xmin);
    const ymax = Number(item.ymax);
    const xmax = Number(item.xmax);

    if (![ymin, xmin, ymax, xmax].every((v) => Number.isFinite(v))) {
      continue;
    }

    const y1 =
      Math.max(0, Math.min(990, Math.min(ymin, ymax))) / 1000;

    const x1 =
      Math.max(0, Math.min(990, Math.min(xmin, xmax))) / 1000;

    const y2 =
      Math.max(
        y1 * 1000 + 10,
        Math.min(1000, Math.max(ymin, ymax))
      ) / 1000;

    const x2 =
      Math.max(
        x1 * 1000 + 10,
        Math.min(1000, Math.max(xmin, xmax))
      ) / 1000;

    const rawConf = Number(item.confidence);

    const confidence = Number.isFinite(rawConf)
      ? Math.max(0.05, Math.min(0.99, rawConf > 1 ? rawConf / 100 : rawConf))
      : 0.75;

    findings.push({
      regionNumber: findings.length + 1,
      label,
      displayName: formatVisualDefectDisplayName(label),
      confidence: Number(confidence.toFixed(3)),
      x: Number(x1.toFixed(4)),
      y: Number(y1.toFixed(4)),
      width: Number(
        Math.max(0.015, Math.min(1 - x1, x2 - x1)).toFixed(4)
      ),
      height: Number(
        Math.max(0.015, Math.min(1 - y1, y2 - y1)).toFixed(4)
      ),
      reason:
        typeof item.reason === 'string' && item.reason.trim()
          ? item.reason.trim().slice(0, 280)
          : `${formatVisualDefectDisplayName(label)} visible in this region.`,
    });
  }

  return {
    findings,

    materialAssessment:
      typeof parsed.materialAssessment === 'string' &&
      parsed.materialAssessment.trim()
        ? parsed.materialAssessment.trim().slice(0, 120)
        : null,

    summary:
      typeof parsed.summary === 'string' && parsed.summary.trim()
        ? parsed.summary.trim().slice(0, 500)
        : findings.length > 0
          ? `Detected ${findings.length} visual defect region(s).`
          : 'No Stains, Holes, Broken Threads, or Oil Spots were clearly visible in this image.',

    modelDiagnosticNote:
      typeof parsed.modelDiagnosticNote === 'string' &&
      parsed.modelDiagnosticNote.trim()
        ? parsed.modelDiagnosticNote.trim().slice(0, 600)
        : '',
  };
}

export async function renderVisualAnnotatedImage(
  imageBuffer: Buffer,
  findings: VisualInspectionFinding[],
  outputFilename: string
): Promise<string | null> {
  if (findings.length === 0) return null;

  const orientedBuffer = await sharp(imageBuffer)
    .rotate()
    .toBuffer();

  const meta = await sharp(orientedBuffer).metadata();

  const w = meta.width || 640;
  const h = meta.height || 480;

  const markersSvg = findings
    .map((f) => {
      const bx = Math.max(
        2,
        Math.min(Math.max(2, w - 12), Math.round(f.x * w))
      );

      const by = Math.max(
        2,
        Math.min(Math.max(2, h - 12), Math.round(f.y * h))
      );

      const bw = Math.max(
        16,
        Math.min(w - bx, Math.round(f.width * w))
      );

      const bh = Math.max(
        16,
        Math.min(h - by, Math.round(f.height * h))
      );

      const cx = Math.round(bx + bw / 2);
      const cy = Math.round(by + bh / 2);

      const rx = Math.max(14, Math.round(bw / 2 + 6));
      const ry = Math.max(14, Math.round(bh / 2 + 6));

      const color = getStrokeColorForLabel(f.label);

      const labelText =
        `#${f.regionNumber} ${f.displayName} (${Math.round(f.confidence * 100)}%)`
          .replace(/&/g, '&amp;')
          .replace(/</g, '&lt;')
          .replace(/>/g, '&gt;');

      const tagWidth = Math.min(
        w - 4,
        Math.max(64, labelText.length * 7.6 + 16)
      );

      const tagX = Math.max(
        2,
        Math.min(bx, w - tagWidth - 2)
      );

      const tagY =
        by >= 26
          ? by - 24
          : Math.min(h - 24, by + bh + 4);

      return `
        <ellipse
          cx="${cx}"
          cy="${cy}"
          rx="${rx}"
          ry="${ry}"
          fill="${color}"
          fill-opacity="0.14"
          stroke="${color}"
          stroke-width="3.5"
        />

        <rect
          x="${bx}"
          y="${by}"
          width="${bw}"
          height="${bh}"
          fill="none"
          stroke="${color}"
          stroke-width="1.5"
          stroke-dasharray="5 3"
        />

        <rect
          x="${tagX}"
          y="${tagY}"
          width="${tagWidth}"
          height="22"
          fill="${color}"
          rx="4"
        />

        <text
          x="${tagX + 7}"
          y="${tagY + 15}"
          fill="#FFFFFF"
          font-family="sans-serif"
          font-size="12"
          font-weight="bold"
        >${labelText}</text>
      `;
    })
    .join('\n');

  const svgOverlay = Buffer.from(
    `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">${markersSvg}</svg>`
  );

  const outPath = resolveSafePath(UPLOADS_DIR, outputFilename);

  await sharp(orientedBuffer)
    .composite([
      {
        input: svgOverlay,
        top: 0,
        left: 0,
      },
    ])
    .png()
    .toFile(outPath);

  return `/api/uploads/${outputFilename}?v=${Date.now()}`;
}

export async function runVisualDefectInspection(
  imageBuffer: Buffer,
  section: SectionRecord
): Promise<VisualInspectionResult> {
  const t0 = process.hrtime.bigint();

  const ai = getAiClient();

  // Resize large images before sending them to Gemini.
  // Aspect ratio is preserved, and the original image is still used
  // for annotation, so the displayed image is not reduced in quality.
  const orientedJpeg = await sharp(imageBuffer)
    .rotate()
    .resize({
      width: 1536,
      height: 1536,
      fit: 'inside',
      withoutEnlargement: true,
    })
    .jpeg({
      quality: 88,
      mozjpeg: true,
    })
    .toBuffer();

  const detectedFormat = validateImageMagicBytes(orientedJpeg);

  const mimeType =
    detectedFormat === 'png' ? 'image/png' : 'image/jpeg';

  const base64Data = orientedJpeg.toString('base64');

  const onnxSummary = [
    `Local ONNX classifier top prediction: ${section.defectCategory || 'none'}${
      section.confidence !== null
        ? ` (${(section.confidence * 100).toFixed(1)}%)`
        : ''
    }`,
    `Local ONNX localizer boxes: ${section.defectBoxes.length} (snapshot: ${section.modelSnapshot.localizer})`,
    `Local material classifier: ${section.materialPrediction || 'Unknown'}`,
    `Quality condition: ${section.qualityMetrics.imageCondition}, uniformity ${Math.round(section.qualityMetrics.lightingUniformity * 100)}%`,
  ].join('\n');

  const prompt = [
    'Inspect this textile fabric image carefully across every region — including cut/torn edges, corners, folds, and shadowed areas.',
    'Check specifically for these 4 defect categories and distinguish them accurately from shadows or normal weave:',
    '- "hole": any puncture, tear, perforation, or missing-yarn gap where darker background, underlying fabric, or skin shows through. Check carefully near corners and folds too — even small round punctures ARE holes.',
    '- "broken_end": snapped, pulled, frayed, loose, or protruding yarn/thread strands sticking out along cut/torn fabric edges/borders OR across the fabric surface, as well as pulled/missing warp or weft thread lines. Inspect all left/right/bottom fabric edges closely for hanging or sticking-out loose threads.',
    '- "oil_spot": ONLY a true localized greasy/oily translucent ring, wet oil drop, or glossy darkened oil blob sitting directly ON the yarn weave with a distinct spot perimeter.',
    '- "stain": localized dirt, dye, ink, rust, or water discoloration patch with a clear stain perimeter (not an oil ring).',
    '',
    'CRITICAL ANTI-FALSE-POSITIVE RULE FOR OIL SPOTS vs SHADOWS:',
    '- Fabric folds, creases, wrinkles, finger/hand shadows, and uneven room illumination create broad soft dark bands or shading gradients across cloth. Those are SHADOWS, NEVER oil_spot or stain!',
    '- Do NOT label a fold shadow, wrinkle shading, or camera lighting gradient as oil_spot or stain.',
    '',
    'For every genuine defect visible, return its tight bounding coordinates on a 0..1000 scale (ymin, xmin, ymax, xmax where 0,0 is top-left and 1000,1000 is bottom-right), confidence (0..1), and a short visual reason.',
    'Also provide a brief visual materialAssessment (Cotton, Polyester, Cotton Mixed, or Uncertain), a concise overall summary, and a modelDiagnosticNote explaining any discrepancy with the local ONNX pipeline context below (especially if ONNX predicted oil_spot due to fold shadows or missed visible holes/broken threads):',
    onnxSummary,
  ].join('\n');

  let usedModel: string = GEMINI_VISION_MODELS[0];

  let rawText: string | undefined;

  let lastErr: unknown;

  for (const model of GEMINI_VISION_MODELS) {
    let timeoutHandle: ReturnType<typeof setTimeout> | undefined;

    try {
      const requestPromise = ai.interactions.create({
        model,

        system_instruction:
          'You are a careful textile quality-control computer vision inspector. Scan both the fabric interior and all edges/borders. Mark every genuine hole, broken/protruding/frayed thread (broken_end), true oil spot (oil_spot), and stain with tight 0..1000 coordinates. Never mistake fabric crease/fold shadows for oil spots.',

        input: [
          {
            type: 'image',
            mime_type: mimeType,
            data: base64Data,
          },
          {
            type: 'text',
            text: prompt,
          },
        ],

        store: false,

        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'object',

            properties: {
              findings: {
                type: 'array',

                items: {
                  type: 'object',

                  properties: {
                    label: {
                      type: 'string',
                      description:
                        'One of: oil_spot, stain, hole, broken_end',
                    },

                    confidence: {
                      type: 'number',
                    },

                    ymin: {
                      type: 'number',
                    },

                    xmin: {
                      type: 'number',
                    },

                    ymax: {
                      type: 'number',
                    },

                    xmax: {
                      type: 'number',
                    },

                    reason: {
                      type: 'string',
                    },
                  },

                  required: [
                    'label',
                    'confidence',
                    'ymin',
                    'xmin',
                    'ymax',
                    'xmax',
                    'reason',
                  ],
                },
              },

              materialAssessment: {
                type: 'string',
              },

              summary: {
                type: 'string',
              },

              modelDiagnosticNote: {
                type: 'string',
              },
            },

            required: [
              'findings',
              'materialAssessment',
              'summary',
              'modelDiagnosticNote',
            ],
          },
        },
      });

      // Prevent a request from waiting indefinitely.
      const timeoutPromise = new Promise<never>((_, reject) => {
        timeoutHandle = setTimeout(() => {
          const timeoutError = new Error(
            `Visual AI request timed out after ${GEMINI_REQUEST_TIMEOUT_MS}ms on ${model}.`
          );

          reject(timeoutError);
        }, GEMINI_REQUEST_TIMEOUT_MS);
      });

      const interaction = await Promise.race([
        requestPromise,
        timeoutPromise,
      ]);

      usedModel = model;

      rawText = interaction.output_text?.trim();

      if (rawText) {
        break;
      }

      throw new Error(
        `Gemini returned an empty response from ${model}.`
      );
    } catch (err) {
      lastErr = err;

      const isLastModel =
        model === GEMINI_VISION_MODELS[GEMINI_VISION_MODELS.length - 1];

      if (isRetryableCapacityError(err) && !isLastModel) {
        await new Promise((resolve) => setTimeout(resolve, 400));
        continue;
      }

      throw err;
    } finally {
      if (timeoutHandle) {
        clearTimeout(timeoutHandle);
      }
    }
  }

  if (!rawText) {
    if (lastErr instanceof Error) {
      throw lastErr;
    }

    throw new Error(
      'Gemini Vision inspector returned an empty response.'
    );
  }

  const parsed = parseVisualInspectionJson(rawText);

  const visionFilename = `${section.id}_vision.png`;

  let annotatedImageUrl: string | null = null;

  if (parsed.findings.length > 0) {
    annotatedImageUrl = await renderVisualAnnotatedImage(
      imageBuffer,
      parsed.findings,
      visionFilename
    );
  } else {
    try {
      const existingPath = resolveSafePath(
        UPLOADS_DIR,
        visionFilename
      );

      if (fs.existsSync(existingPath)) {
        fs.unlinkSync(existingPath);
      }
    } catch {
      // Ignore cleanup errors.
    }
  }

  const latencyMs = Number(
    (Number(process.hrtime.bigint() - t0) / 1e6).toFixed(1)
  );

  return {
    provider: usedModel,
    analyzedAt: new Date().toISOString(),
    annotatedImageUrl,
    findings: parsed.findings,
    materialAssessment: parsed.materialAssessment,
    summary: parsed.summary,
    modelDiagnosticNote: parsed.modelDiagnosticNote,
    latencyMs,
  };
}