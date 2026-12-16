import sharp from 'sharp';
import type {
  CalibrationSettings,
  EnhancementRecommendation,
  ImageConditionLabel,
  QualityIssue,
  QualityMetrics,
  QualitySeverity,
} from '../src/types/inspection.ts';

const REGION_NAMES = [
  'top-left corner',
  'top edge',
  'top-right corner',
  'left side',
  'center area',
  'right side',
  'bottom-left corner',
  'bottom edge',
  'bottom-right corner',
];

export function validateImageMagicBytes(buffer: Buffer): 'jpeg' | 'png' | null {
  if (buffer.length < 12) return null;
  if (buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff) {
    return 'jpeg';
  }
  if (
    buffer[0] === 0x89 &&
    buffer[1] === 0x50 &&
    buffer[2] === 0x4e &&
    buffer[3] === 0x47 &&
    buffer[4] === 0x0d &&
    buffer[5] === 0x0a &&
    buffer[6] === 0x1a &&
    buffer[7] === 0x0a
  ) {
    return 'png';
  }
  return null;
}

export function computeDHashFromGray(gray: Uint8Array, width: number, height: number): string {
  let bits = '';
  for (let y = 0; y < 8; y++) {
    const sy = Math.min(height - 1, Math.floor((y + 0.5) * (height / 8)));
    for (let x = 0; x < 8; x++) {
      const sx1 = Math.min(width - 1, Math.floor(x * (width / 9)));
      const sx2 = Math.min(width - 1, Math.floor((x + 1) * (width / 9)));
      bits += gray[sy * width + sx1] > gray[sy * width + sx2] ? '1' : '0';
    }
  }
  let hex = '';
  for (let i = 0; i < 64; i += 4) {
    hex += parseInt(bits.slice(i, i + 4), 2).toString(16);
  }
  return hex;
}

export function hammingDistanceHex(a: string, b: string): number {
  if (!a || !b || a.length !== b.length) return 64;
  let dist = 0;
  for (let i = 0; i < a.length; i++) {
    const x = parseInt(a[i], 16) ^ parseInt(b[i], 16);
    dist += (x & 1) + ((x >> 1) & 1) + ((x >> 2) & 1) + ((x >> 3) & 1);
  }
  return dist;
}

export interface ServerImageAnalysisResult {
  qualityMetrics: QualityMetrics;
  dhash: string;
  tensorNCHW: Float32Array;
  tensorWidth: number;
  tensorHeight: number;
  preprocessingMs: number;
}

const IMAGENET_MEAN = [0.485, 0.456, 0.406];
const IMAGENET_STD = [0.229, 0.224, 0.225];

export async function createPreviewDataUrl(buffer: Buffer): Promise<string> {
  const thumb = await sharp(buffer)
    .rotate()
    .resize(480, 360, { fit: 'inside', withoutEnlargement: true })
    .jpeg({ quality: 82 })
    .toBuffer();
  return `data:image/jpeg;base64,${thumb.toString('base64')}`;
}

/**
 * Applies conservative low-frequency illumination-field normalization.
 * Estimates ONLY the smooth ambient light gradient using a heavily blurred 24x24 field
 * and limits gain ratios to [0.70, 1.45] with 65% blend so authentic fabric defects
 * (holes, stains, broken threads) are never masked or erased.
 */
export async function applySafeIlluminationCorrection(buffer: Buffer): Promise<Buffer> {
  const base = sharp(buffer, { failOn: 'error' }).rotate().removeAlpha();
  const { data: origRgb, info } = await base.raw().toBuffer({ resolveWithObject: true });
  const w = info.width;
  const h = info.height;

  // Estimate smooth low-frequency illumination surface via 24x24 downsample + blur + upscale
  const { data: illumRgb } = await sharp(origRgb, { raw: { width: w, height: h, channels: 3 } })
    .resize(24, 24, { fit: 'fill', kernel: sharp.kernel.linear })
    .blur(2.2)
    .resize(w, h, { fit: 'fill', kernel: sharp.kernel.linear })
    .raw()
    .toBuffer({ resolveWithObject: true });

  const totalPixels = w * h;
  let lumSum = 0;
  for (let i = 0; i < totalPixels; i++) {
    const off = i * 3;
    lumSum += 0.299 * illumRgb[off] + 0.587 * illumRgb[off + 1] + 0.114 * illumRgb[off + 2];
  }
  const targetMean = Math.max(95, Math.min(165, lumSum / Math.max(1, totalPixels)));

  const outRgb = Buffer.allocUnsafe(totalPixels * 3);
  const blend = 0.65;

  for (let i = 0; i < totalPixels; i++) {
    const off = i * 3;
    const localL = Math.max(
      18,
      0.299 * illumRgb[off] + 0.587 * illumRgb[off + 1] + 0.114 * illumRgb[off + 2]
    );
    const rawGain = targetMean / localL;
    const safeGain = Math.max(0.7, Math.min(1.45, rawGain));
    const effectiveGain = 1.0 + blend * (safeGain - 1.0);

    outRgb[off] = Math.max(0, Math.min(255, Math.round(origRgb[off] * effectiveGain)));
    outRgb[off + 1] = Math.max(0, Math.min(255, Math.round(origRgb[off + 1] * effectiveGain)));
    outRgb[off + 2] = Math.max(0, Math.min(255, Math.round(origRgb[off + 2] * effectiveGain)));
  }

  return await sharp(outRgb, { raw: { width: w, height: h, channels: 3 } })
    .png()
    .toBuffer();
}

export async function analyzeAndPreprocessImage(
  buffer: Buffer,
  settings: CalibrationSettings,
  targetSize = 224
): Promise<ServerImageAnalysisResult> {
  const t0 = process.hrtime.bigint();

  const image = sharp(buffer, { failOn: 'error' }).rotate();
  const metadata = await image.metadata();
  const origWidth = metadata.width || 0;
  const origHeight = metadata.height || 0;

  if (origWidth < 32 || origHeight < 32) {
    throw new Error('Image dimensions are too small for inspection.');
  }

  const { data: rgbData } = await image
    .resize(targetSize, targetSize, { fit: 'fill', kernel: sharp.kernel.linear })
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const nPixels = targetSize * targetSize;
  const gray = new Uint8Array(nPixels);
  const tensorNCHW = new Float32Array(3 * nPixels);

  let lumSum = 0;
  let skinPixels = 0;

  for (let i = 0; i < nPixels; i++) {
    const r = rgbData[i * 3];
    const g = rgbData[i * 3 + 1];
    const b = rgbData[i * 3 + 2];

    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    gray[i] = y;
    lumSum += y;

    const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
    const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
    if (y > 60 && cb >= 77 && cb <= 127 && cr >= 133 && cr <= 173) {
      skinPixels++;
    }

    tensorNCHW[i] = (r / 255 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
    tensorNCHW[nPixels + i] = (g / 255 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
    tensorNCHW[2 * nPixels + i] = (b / 255 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
  }

  const brightness = lumSum / nPixels;
  const skinIntrusionRatio = skinPixels / nPixels;

  let lapSum = 0;
  let lapSqSum = 0;
  let noiseAbsSum = 0;
  let edgeSum = 0;
  let interiorCount = 0;

  const blockMean = new Float64Array(9);
  const blockCount = new Int32Array(9);
  const cellEdge = new Float64Array(36);
  const cellCount = new Int32Array(36);

  for (let row = 1; row < targetSize - 1; row++) {
    const bRow = Math.min(2, Math.floor((row * 3) / targetSize));
    const cRow = Math.min(5, Math.floor((row * 6) / targetSize));
    for (let col = 1; col < targetSize - 1; col++) {
      const idx = row * targetSize + col;
      const c = gray[idx];
      const top = gray[idx - targetSize];
      const bottom = gray[idx + targetSize];
      const left = gray[idx - 1];
      const right = gray[idx + 1];

      const lap = 4 * c - top - bottom - left - right;
      lapSum += lap;
      lapSqSum += lap * lap;

      const tl = gray[idx - targetSize - 1];
      const tr = gray[idx - targetSize + 1];
      const bl = gray[idx + targetSize - 1];
      const br = gray[idx + targetSize + 1];
      const immerkaer = tl - 2 * top + tr - 2 * left + 4 * c - 2 * right + bl - 2 * bottom + br;
      noiseAbsSum += Math.abs(immerkaer);

      const gx = right - left;
      const gy = bottom - top;
      const grad = Math.sqrt(gx * gx + gy * gy);
      edgeSum += grad;

      const bCol = Math.min(2, Math.floor((col * 3) / targetSize));
      const bIdx = bRow * 3 + bCol;
      blockMean[bIdx] += c;
      blockCount[bIdx]++;

      const cCol = Math.min(5, Math.floor((col * 6) / targetSize));
      const cIdx = cRow * 6 + cCol;
      cellEdge[cIdx] += grad;
      cellCount[cIdx]++;

      interiorCount++;
    }
  }

  const lapMean = lapSum / Math.max(1, interiorCount);
  const sharpness = Math.max(0, lapSqSum / Math.max(1, interiorCount) - lapMean * lapMean);
  const noiseEstimate =
    (noiseAbsSum / Math.max(1, interiorCount)) * Math.sqrt(Math.PI / 2) / 6;
  const meanGrad = edgeSum / Math.max(1, interiorCount);
  const blurScore = Math.max(0, Math.min(100, 100 - Math.min(100, sharpness / 4.5 + meanGrad * 1.4)));

  // Spatial 3x3 illumination & shadow analysis
  let minBlock = 255;
  let maxBlock = 0;
  let minBlockIdx = 0;
  let maxBlockIdx = 0;
  const blockAvgs: number[] = [];
  for (let i = 0; i < 9; i++) {
    const m = blockMean[i] / Math.max(1, blockCount[i]);
    blockAvgs.push(m);
    if (m < minBlock) {
      minBlock = m;
      minBlockIdx = i;
    }
    if (m > maxBlock) {
      maxBlock = m;
      maxBlockIdx = i;
    }
  }
  const lightingUniformity = maxBlock > 1 ? Math.max(0, Math.min(1, minBlock / maxBlock)) : 0;
  const illuminationSpread = Math.max(0, maxBlock - minBlock);
  const shadowRegion = lightingUniformity < settings.uniformityMin ? REGION_NAMES[minBlockIdx] : null;
  const hotspotDetected = maxBlock > 222 && maxBlock > brightness * 1.32;

  let activeCells = 0;
  let weightedX = 0;
  let weightedY = 0;
  let weightTotal = 0;
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) {
      const idx = r * 6 + c;
      const avgGrad = cellEdge[idx] / Math.max(1, cellCount[idx]);
      if (avgGrad >= 4.2) {
        activeCells++;
        weightedX += ((c + 0.5) / 6) * avgGrad;
        weightedY += ((r + 0.5) / 6) * avgGrad;
        weightTotal += avgGrad;
      }
    }
  }

  const fabricCoverage = activeCells / 36;
  const cx = weightTotal > 0 ? weightedX / weightTotal : 0.5;
  const cy = weightTotal > 0 ? weightedY / weightTotal : 0.5;
  const centerOffsetRatio = Math.sqrt((cx - 0.5) ** 2 + (cy - 0.5) ** 2) * 1.414;

  // Build structured, plain-language quality issues with minor vs severe distinction
  const issues: QualityIssue[] = [];
  const rejectionReasons: string[] = [];

  if (origWidth < settings.minResolutionWidth || origHeight < settings.minResolutionHeight) {
    const msg = `Image resolution (${origWidth}×${origHeight}) is too small for reliable weave inspection (minimum ${settings.minResolutionWidth}×${settings.minResolutionHeight}).`;
    rejectionReasons.push(msg);
    issues.push({
      code: 'LOW_RESOLUTION',
      severity: 'severe',
      title: 'Low Image Resolution',
      explanation: msg,
      affectedRegion: null,
      suggestions: [
        'Capture or upload a higher-resolution fabric image.',
        'Move the camera slightly closer while keeping the fabric sharp.',
      ],
    });
  }

  if (brightness < settings.brightnessMin) {
    const isSevere = brightness < settings.brightnessSevereMin;
    const msg = isSevere
      ? `The fabric image is very dark (brightness ${brightness.toFixed(0)}/255), hiding weave and defect details.`
      : `Lighting is slightly too dim (brightness ${brightness.toFixed(0)}/255).`;
    rejectionReasons.push(msg);
    issues.push({
      code: 'LOW_BRIGHTNESS',
      severity: isSevere ? 'severe' : 'minor',
      title: isSevere ? 'Severe Underexposure (Too Dark)' : 'Low Lighting',
      explanation: msg,
      affectedRegion: null,
      suggestions: [
        'Improve the lighting around the fabric.',
        'Move the fabric to a well-lit area with even ambient light.',
      ],
    });
  } else if (brightness > settings.brightnessMax) {
    const isSevere = brightness > settings.brightnessSevereMax;
    const msg = isSevere
      ? `The image is heavily overexposed (brightness ${brightness.toFixed(0)}/255), washing out fabric texture.`
      : `Brightness is slightly too high (brightness ${brightness.toFixed(0)}/255).`;
    rejectionReasons.push(msg);
    issues.push({
      code: 'HIGH_BRIGHTNESS',
      severity: isSevere ? 'severe' : 'minor',
      title: isSevere ? 'Severe Overexposure (Too Bright)' : 'High Brightness',
      explanation: msg,
      affectedRegion: null,
      suggestions: [
        'Avoid direct harsh light.',
        'Diffuse or dim overhead lamps so weave threads remain visible.',
      ],
    });
  }

  if (lightingUniformity < settings.uniformityMin) {
    const isSevere = lightingUniformity < settings.uniformitySevereMin;
    const dropPct = Math.round((1 - lightingUniformity) * 100);
    const affected = REGION_NAMES[minBlockIdx];
    const brightRegion = REGION_NAMES[maxBlockIdx];
    const explanation = hotspotDetected
      ? `Direct harsh light creates a bright spot in the ${brightRegion} while the ${affected} is ${dropPct}% darker (uniformity ${(lightingUniformity * 100).toFixed(0)}%).`
      : `A shadow or uneven light across the ${affected} makes that area ${dropPct}% darker than the ${brightRegion} (uniformity ${(lightingUniformity * 100).toFixed(0)}%).`;

    rejectionReasons.push(explanation);
    issues.push({
      code: hotspotDetected ? 'HARSH_LIGHT' : 'SHADOW_DETECTED',
      severity: isSevere ? 'severe' : 'minor',
      title: isSevere
        ? 'Severe Shadow / Uneven Illumination'
        : hotspotDetected
          ? 'Direct Harsh Light & Shadow'
          : 'Uneven Illumination Across Fabric',
      explanation,
      affectedRegion: affected,
      suggestions: [
        'Move the fabric away from shadows.',
        'Improve the lighting around the fabric.',
        'Avoid direct harsh light.',
        'Keep lighting uniform across the fabric.',
      ],
    });
  }

  if (sharpness < settings.sharpnessMin || blurScore > settings.blurMax) {
    const isSevere = sharpness < settings.sharpnessSevereMin;
    const explanation = isSevere
      ? `The fabric texture is severely blurred (sharpness ${sharpness.toFixed(0)}), which can hide broken threads or small holes.`
      : `The image is slightly soft or out of focus (sharpness ${sharpness.toFixed(0)}).`;
    rejectionReasons.push(explanation);
    issues.push({
      code: 'BLURRY',
      severity: isSevere ? 'severe' : 'minor',
      title: isSevere ? 'Severe Focus / Motion Blur' : 'Slight Image Blur',
      explanation,
      affectedRegion: null,
      suggestions: [
        'Hold the camera and fabric steady before capturing.',
        'Refocus on the fabric surface or retake the photo.',
      ],
    });
  }

  if (noiseEstimate > settings.noiseMax) {
    const isSevere = noiseEstimate > settings.noiseSevereMax;
    const explanation = `High camera sensor grain detected (noise σ = ${noiseEstimate.toFixed(1)}), which may resemble tiny defects.`;
    rejectionReasons.push(explanation);
    issues.push({
      code: 'HIGH_NOISE',
      severity: isSevere ? 'severe' : 'minor',
      title: isSevere ? 'Severe Image Noise' : 'Moderate Sensor Noise',
      explanation,
      affectedRegion: null,
      suggestions: [
        'Improve the lighting around the fabric so the camera uses lower ISO.',
        'Keep lighting uniform across the fabric.',
      ],
    });
  }

  if (fabricCoverage < settings.coverageMin) {
    const isSevere = fabricCoverage < 0.2;
    const explanation = `Fabric texture covers only ${(fabricCoverage * 100).toFixed(0)}% of the inspection area.`;
    rejectionReasons.push(explanation);
    issues.push({
      code: 'LOW_COVERAGE',
      severity: isSevere ? 'severe' : 'minor',
      title: 'Low Fabric Coverage',
      explanation,
      affectedRegion: null,
      suggestions: [
        'Center the fabric inside the frame so it fills the inspection region.',
        'Move the camera slightly closer to the fabric.',
      ],
    });
  }

  const hasSevere = issues.some((i) => i.severity === 'severe');
  const qualitySeverity: QualitySeverity =
    issues.length === 0 ? 'pass' : hasSevere ? 'severe_failure' : 'minor_warning';

  let imageCondition: ImageConditionLabel = 'Standard';
  if (brightness < settings.brightnessMin) imageCondition = 'Low Brightness';
  else if (brightness > settings.brightnessMax) imageCondition = 'High Brightness';
  else if (lightingUniformity < settings.uniformityMin) imageCondition = 'Uneven Illumination';
  else if (sharpness < settings.sharpnessMin || blurScore > settings.blurMax) imageCondition = 'Blurry';
  else if (noiseEstimate > settings.noiseMax) imageCondition = 'High Noise';
  else if (fabricCoverage < settings.coverageMin) imageCondition = 'Low Coverage';

  // Evaluate whether illumination correction is appropriate before AI inference
  let enhancementRecommendation: EnhancementRecommendation;
  const hasUnevenLight = lightingUniformity < settings.uniformityMin;
  const severelyBlurryOrClipped =
    sharpness < settings.sharpnessSevereMin ||
    brightness < settings.brightnessSevereMin ||
    brightness > settings.brightnessSevereMax ||
    origWidth < settings.minResolutionWidth ||
    origHeight < settings.minResolutionHeight;

  if (!hasUnevenLight) {
    enhancementRecommendation = {
      appropriate: false,
      reason: 'Lighting is already uniform; original image is preserved without alteration.',
      method: null,
    };
  } else if (!settings.allowIlluminationCorrection) {
    enhancementRecommendation = {
      appropriate: false,
      reason: 'Illumination correction is disabled in lab settings; recapture under even light.',
      method: null,
    };
  } else if (severelyBlurryOrClipped || lightingUniformity < settings.uniformitySevereMin) {
    enhancementRecommendation = {
      appropriate: false,
      reason:
        'Lighting drop or blur is too severe for safe correction—enhancing could amplify noise or distort fabric texture. Recapturing the image is recommended.',
      method: null,
    };
  } else {
    enhancementRecommendation = {
      appropriate: true,
      reason:
        'Moderate uneven lighting detected while fabric weave remains sharp. Safe low-frequency illumination normalization can balance shadows without masking localized defects.',
      method: 'Low-Frequency Illumination Field Normalization (Gain Clamped [0.70, 1.45], α=0.65)',
    };
  }

  const roiStatus =
    qualitySeverity === 'pass'
      ? 'ready'
      : qualitySeverity === 'minor_warning'
        ? 'adjusting'
        : 'unacceptable';

  const dhash = computeDHashFromGray(gray, targetSize, targetSize);
  const t1 = process.hrtime.bigint();
  const preprocessingMs = Number(t1 - t0) / 1e6;

  return {
    qualityMetrics: {
      brightness: Number(brightness.toFixed(1)),
      sharpness: Number(sharpness.toFixed(1)),
      blurScore: Number(blurScore.toFixed(1)),
      noiseEstimate: Number(noiseEstimate.toFixed(2)),
      lightingUniformity: Number(lightingUniformity.toFixed(2)),
      illuminationSpread: Number(illuminationSpread.toFixed(1)),
      shadowRegion,
      fabricCoverage: Number(fabricCoverage.toFixed(2)),
      centerOffsetRatio: Number(centerOffsetRatio.toFixed(2)),
      motionDelta: 0,
      skinIntrusionRatio: Number(skinIntrusionRatio.toFixed(3)),
      resolution: { width: origWidth, height: origHeight },
      imageCondition,
      qualitySeverity,
      roiStatus,
      guidanceMessage:
        issues.length === 0
          ? 'Image quality is suitable for inspection.'
          : issues[0].explanation,
      guidanceCode: issues.length === 0 ? 'READY' : issues[0].code,
      rejectionReasons,
      issues,
      enhancementRecommendation,
    },
    dhash,
    tensorNCHW,
    tensorWidth: targetSize,
    tensorHeight: targetSize,
    preprocessingMs: Number(preprocessingMs.toFixed(2)),
  };
}
