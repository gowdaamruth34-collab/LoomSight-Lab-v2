import type {
  CalibrationSettings,
  ImageConditionLabel,
  QualityIssue,
  QualityMetrics,
  QualitySeverity,
  RoiStatus,
} from '../types/inspection';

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

export interface RoiBoxNormalized {
  x: number;
  y: number;
  width: number;
  height: number;
}

export const DEFAULT_ROI_BOX: RoiBoxNormalized = {
  x: 0.18,
  y: 0.14,
  width: 0.64,
  height: 0.72,
};

const ANALYSIS_SIZE = 192;

export function computeDHash(gray: Uint8Array, width: number, height: number): string {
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

export function hammingHex(a: string, b: string): number {
  if (!a || !b || a.length !== b.length) return 64;
  let dist = 0;
  for (let i = 0; i < a.length; i++) {
    const x = parseInt(a[i], 16) ^ parseInt(b[i], 16);
    dist += (x & 1) + ((x >> 1) & 1) + ((x >> 2) & 1) + ((x >> 3) & 1);
  }
  return dist;
}

export class FrameQualityEvaluator {
  private prevGray: Uint8Array | null = null;
  private smoothedStatus: RoiStatus = 'adjusting';
  private pendingStatus: RoiStatus = 'adjusting';
  private pendingStatusFrames = 0;
  private readySinceMs: number | null = null;

  reset(): void {
    this.prevGray = null;
    this.smoothedStatus = 'adjusting';
    this.pendingStatus = 'adjusting';
    this.pendingStatusFrames = 0;
    this.readySinceMs = null;
  }

  evaluateCanvasRoi(
    canvas: HTMLCanvasElement,
    sourceWidth: number,
    sourceHeight: number,
    settings: CalibrationSettings
  ): {
    metrics: QualityMetrics;
    dhash: string;
    readyElapsedMs: number;
  } {
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      throw new Error('Canvas 2D context unavailable.');
    }

    const imgData = ctx.getImageData(0, 0, ANALYSIS_SIZE, ANALYSIS_SIZE);
    const rgba = imgData.data;
    const n = ANALYSIS_SIZE * ANALYSIS_SIZE;
    const gray = new Uint8Array(n);

    let lumSum = 0;
    let skinPixels = 0;
    let motionAbsSum = 0;

    for (let i = 0; i < n; i++) {
      const r = rgba[i * 4];
      const g = rgba[i * 4 + 1];
      const b = rgba[i * 4 + 2];
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      gray[i] = y;
      lumSum += y;

      if (this.prevGray) {
        motionAbsSum += Math.abs(y - this.prevGray[i]);
      }

      const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
      if (y > 60 && cb >= 77 && cb <= 127 && cr >= 133 && cr <= 173) {
        skinPixels++;
      }
    }

    const motionDelta = this.prevGray ? motionAbsSum / n : 0;
    this.prevGray = gray;

    const brightness = lumSum / n;
    const skinIntrusionRatio = skinPixels / n;

    let lapSum = 0;
    let lapSqSum = 0;
    let noiseAbsSum = 0;
    let edgeSum = 0;
    let interiorCount = 0;

    const blockMean = new Float64Array(9);
    const blockCount = new Int32Array(9);
    const cellEdge = new Float64Array(36);
    const cellCount = new Int32Array(36);

    for (let row = 1; row < ANALYSIS_SIZE - 1; row++) {
      const bRow = Math.min(2, Math.floor((row * 3) / ANALYSIS_SIZE));
      const cRow = Math.min(5, Math.floor((row * 6) / ANALYSIS_SIZE));
      for (let col = 1; col < ANALYSIS_SIZE - 1; col++) {
        const idx = row * ANALYSIS_SIZE + col;
        const c = gray[idx];
        const top = gray[idx - ANALYSIS_SIZE];
        const bottom = gray[idx + ANALYSIS_SIZE];
        const left = gray[idx - 1];
        const right = gray[idx + 1];

        const lap = 4 * c - top - bottom - left - right;
        lapSum += lap;
        lapSqSum += lap * lap;

        const tl = gray[idx - ANALYSIS_SIZE - 1];
        const tr = gray[idx - ANALYSIS_SIZE + 1];
        const bl = gray[idx + ANALYSIS_SIZE - 1];
        const br = gray[idx + ANALYSIS_SIZE + 1];
        const immerkaer =
          tl - 2 * top + tr - 2 * left + 4 * c - 2 * right + bl - 2 * bottom + br;
        noiseAbsSum += Math.abs(immerkaer);

        const grad = Math.hypot(right - left, bottom - top);
        edgeSum += grad;

        const bIdx = bRow * 3 + Math.min(2, Math.floor((col * 3) / ANALYSIS_SIZE));
        blockMean[bIdx] += c;
        blockCount[bIdx]++;

        const cIdx = cRow * 6 + Math.min(5, Math.floor((col * 6) / ANALYSIS_SIZE));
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

    let minBlock = 255;
    let maxBlock = 0;
    let minBlockIdx = 0;
    for (let i = 0; i < 9; i++) {
      const m = blockMean[i] / Math.max(1, blockCount[i]);
      if (m < minBlock) {
        minBlock = m;
        minBlockIdx = i;
      }
      if (m > maxBlock) maxBlock = m;
    }
    const lightingUniformity = maxBlock > 1 ? Math.max(0, Math.min(1, minBlock / maxBlock)) : 0;
    const illuminationSpread = Math.max(0, maxBlock - minBlock);
    const shadowRegion =
      lightingUniformity < settings.uniformityMin ? REGION_NAMES[minBlockIdx] : null;

    let activeCells = 0;
    let weightedX = 0;
    let weightedY = 0;
    let weightTotal = 0;
    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < 6; c++) {
        const idx = r * 6 + c;
        const avgGrad = cellEdge[idx] / Math.max(1, cellCount[idx]);
        if (avgGrad >= 4.0) {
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
    const centerOffsetRatio = Math.hypot(cx - 0.5, cy - 0.5) * 1.414;

    const rejectionReasons: string[] = [];
    let guidanceMessage = 'Clear view! Hold camera steady to scan defects.';
    let guidanceCode = 'READY';
    let rawStatus: RoiStatus = 'ready';
    let imageCondition: ImageConditionLabel = 'Standard';

    if (
      sourceWidth < settings.minResolutionWidth ||
      sourceHeight < settings.minResolutionHeight
    ) {
      rejectionReasons.push(`Resolution ${sourceWidth}x${sourceHeight} below minimum.`);
      guidanceMessage = 'Camera resolution is too low for fabric inspection.';
      guidanceCode = 'LOW_RESOLUTION';
      rawStatus = 'unacceptable';
    } else if (skinIntrusionRatio > settings.skinMax) {
      rejectionReasons.push('Hand or skin detected inside the inspection box.');
      guidanceMessage = 'Move your hand away from the inspection box.';
      guidanceCode = 'HAND_INTRUSION';
      rawStatus = 'unacceptable';
    } else if (motionDelta > settings.motionMax) {
      rejectionReasons.push(`Motion delta ${motionDelta.toFixed(1)} exceeds stability limit.`);
      guidanceMessage = 'Hold the camera and fabric steady.';
      guidanceCode = 'UNSTABLE';
      imageCondition = 'Unstable';
      rawStatus = 'adjusting';
    } else if (brightness < settings.brightnessMin) {
      rejectionReasons.push('Brightness too low.');
      guidanceMessage = 'Too dark — move to brighter lighting.';
      guidanceCode = 'LOW_BRIGHTNESS';
      imageCondition = 'Low Brightness';
      rawStatus = 'unacceptable';
    } else if (brightness > settings.brightnessMax) {
      rejectionReasons.push('Brightness too high.');
      guidanceMessage = 'Too bright / glare — reduce direct light.';
      guidanceCode = 'HIGH_BRIGHTNESS';
      imageCondition = 'High Brightness';
      rawStatus = 'unacceptable';
    } else if (lightingUniformity < settings.uniformityMin) {
      rejectionReasons.push('Uneven illumination or shadow across ROI.');
      guidanceMessage = 'Uneven light or shadow — adjust fabric angle or lighting.';
      guidanceCode = 'UNEVEN_LIGHTING';
      imageCondition = 'Uneven Illumination';
      rawStatus = 'adjusting';
    } else if (fabricCoverage < settings.coverageMin) {
      rejectionReasons.push('Fabric covers too little of the inspection box.');
      guidanceMessage =
        fabricCoverage < 0.2
          ? 'Positioning incorrect — center the fabric inside the box and move camera closer.'
          : 'Move camera closer so fabric fills the inspection box.';
      guidanceCode = 'LOW_COVERAGE';
      imageCondition = 'Low Coverage';
      rawStatus = 'unacceptable';
    } else if (centerOffsetRatio > settings.centerOffsetMax) {
      rejectionReasons.push('Fabric texture is off-center.');
      guidanceMessage = 'Positioning incorrect — center the fabric inside the inspection box.';
      guidanceCode = 'OFF_CENTER';
      rawStatus = 'unacceptable';
    } else if (sharpness < settings.sharpnessMin || blurScore > settings.blurMax) {
      rejectionReasons.push('Image sharpness is too low (blurry).');
      guidanceMessage =
        fabricCoverage >= 0.72
          ? 'Camera may be too close — move camera slightly farther back for clear focus.'
          : 'Image is blurry — hold steady and adjust camera distance for clarity.';
      guidanceCode = 'BLURRY';
      imageCondition = 'Blurry';
      rawStatus = 'unacceptable';
    } else if (noiseEstimate > settings.noiseMax) {
      rejectionReasons.push('Image sensor noise exceeds limit.');
      guidanceMessage = 'High camera noise — improve lighting for clearer weave detail.';
      guidanceCode = 'HIGH_NOISE';
      imageCondition = 'High Noise';
      rawStatus = 'adjusting';
    }

    // Hysteresis to prevent ROI color flickering (require 3 consecutive frames to change color)
    if (rawStatus === this.smoothedStatus) {
      this.pendingStatus = rawStatus;
      this.pendingStatusFrames = 0;
    } else {
      if (this.pendingStatus === rawStatus) {
        this.pendingStatusFrames++;
      } else {
        this.pendingStatus = rawStatus;
        this.pendingStatusFrames = 1;
      }
      if (this.pendingStatusFrames >= 3) {
        this.smoothedStatus = rawStatus;
        this.pendingStatusFrames = 0;
      }
    }

    const now = performance.now();
    if (rawStatus === 'ready' && this.smoothedStatus === 'ready') {
      if (this.readySinceMs === null) {
        this.readySinceMs = now;
      }
    } else {
      this.readySinceMs = null;
    }

    const readyElapsedMs = this.readySinceMs !== null ? now - this.readySinceMs : 0;
    if (
      rawStatus === 'ready' &&
      readyElapsedMs >= settings.stableDurationMs * 0.65 &&
      settings.autoCaptureEnabled
    ) {
      guidanceMessage = 'Positioning and quality acceptable. Capturing fabric now.';
      guidanceCode = 'CAPTURING';
    }

    const dhash = computeDHash(gray, ANALYSIS_SIZE, ANALYSIS_SIZE);
    const isSevere =
      rawStatus === 'unacceptable' &&
      (lightingUniformity < settings.uniformitySevereMin ||
        brightness < settings.brightnessSevereMin ||
        brightness > settings.brightnessSevereMax ||
        sharpness < settings.sharpnessSevereMin ||
        fabricCoverage < 0.2 ||
        skinIntrusionRatio > settings.skinMax ||
        sourceWidth < settings.minResolutionWidth ||
        sourceHeight < settings.minResolutionHeight);
    const qualitySeverity: QualitySeverity =
      rejectionReasons.length === 0 ? 'pass' : isSevere ? 'severe_failure' : 'minor_warning';
    const issues: QualityIssue[] =
      rejectionReasons.length === 0
        ? []
        : [
            {
              code:
                guidanceCode === 'UNEVEN_LIGHTING'
                  ? 'SHADOW_DETECTED'
                  : (guidanceCode as QualityIssue['code']),
              severity: isSevere ? 'severe' : 'minor',
              title: imageCondition === 'Standard' ? 'Positioning Adjustment' : imageCondition,
              explanation: guidanceMessage,
              affectedRegion: shadowRegion,
              suggestions:
                guidanceCode === 'UNEVEN_LIGHTING'
                  ? [
                      'Move the fabric away from shadows.',
                      'Improve the lighting around the fabric.',
                      'Avoid direct harsh light.',
                      'Keep lighting uniform across the fabric.',
                    ]
                  : [guidanceMessage],
            },
          ];

    return {
      metrics: {
        brightness: Number(brightness.toFixed(1)),
        sharpness: Number(sharpness.toFixed(1)),
        blurScore: Number(blurScore.toFixed(1)),
        noiseEstimate: Number(noiseEstimate.toFixed(2)),
        lightingUniformity: Number(lightingUniformity.toFixed(2)),
        illuminationSpread: Number(illuminationSpread.toFixed(1)),
        shadowRegion,
        fabricCoverage: Number(fabricCoverage.toFixed(2)),
        centerOffsetRatio: Number(centerOffsetRatio.toFixed(2)),
        motionDelta: Number(motionDelta.toFixed(2)),
        skinIntrusionRatio: Number(skinIntrusionRatio.toFixed(3)),
        resolution: { width: sourceWidth, height: sourceHeight },
        imageCondition,
        qualitySeverity,
        roiStatus: this.smoothedStatus,
        guidanceMessage,
        guidanceCode,
        rejectionReasons,
        issues,
        enhancementRecommendation: {
          appropriate: false,
          reason: 'Evaluated on capture.',
          method: null,
        },
      },
      dhash,
      readyElapsedMs,
    };
  }
}

export function calibrateFromCurrentCameraSample(
  sample: QualityMetrics,
  current: CalibrationSettings
): CalibrationSettings {
  return {
    ...current,
    brightnessMin: Math.max(25, Math.round(sample.brightness * 0.55)),
    brightnessMax: Math.min(245, Math.round(Math.max(175, sample.brightness * 1.45))),
    sharpnessMin: Math.max(20, Math.round(sample.sharpness * 0.55)),
    noiseMax: Math.max(10, Math.round(Math.max(16, sample.noiseEstimate * 1.6))),
    uniformityMin: Math.max(0.45, Number((sample.lightingUniformity * 0.85).toFixed(2))),
  };
}
