import assert from 'node:assert/strict';
import test from 'node:test';
import sharp from 'sharp';
import {
  deriveInspectionStatus,
  evaluateExperimentalMaterial,
  mapYoloBoxesToOriginalImage,
  parseLocalizationBoxes,
  predictExperimentalMaterial,
  runSectionInference,
} from '../server/onnxEngine.ts';
import { DEFAULT_CALIBRATION_SETTINGS, extractUploadFilename } from '../server/storage.ts';
import { computeDominantBatchMaterial } from '../src/components/BatchSummaryCard.tsx';
import {
  classifyRgbToColorName,
  estimateFabricColorFromRgbBuffer,
} from '../server/imageAnalyzer.ts';
import {
  normalizeVisualDefectLabel,
  parseVisualInspectionJson,
} from '../server/geminiInspector.ts';
import {
  countDefectsByLabel,
  formatDefectCoordinates,
  formatDefectDisplayName,
  getDefectBoxGeometryMetrics,
  getUnlocalizedClassifierMessage,
  summarizeDefectChecks,
  summarizePerClassVerification,
} from '../src/utils/defects.ts';
import {
  formatExperimentalMaterialPrediction,
  getUserFacingMaterialLabel,
  normalizeMaterialCategoryLabel,
} from '../src/utils/material.ts';

test('experimental material mapping supports Cotton, Polyester, and Unknown only', () => {
  const classes = ['Cotton', 'Cotton MIxed', 'Polyester'];
  assert.deepEqual(
    predictExperimentalMaterial(classes, [0.8, 0.1, 0.1], 0.65),
    {
      prediction: 'Cotton',
      confidence: 0.8,
      status: 'Experimental Prediction',
      topCategory: 'Cotton',
    }
  );
  assert.deepEqual(
    predictExperimentalMaterial(classes, [0.1, 0.1, 0.8], 0.65),
    {
      prediction: 'Polyester',
      confidence: 0.8,
      status: 'Experimental Prediction',
      topCategory: 'Polyester',
    }
  );
  assert.deepEqual(
    predictExperimentalMaterial(classes, [0.1, 0.8, 0.1], 0.65),
    {
      prediction: 'Unknown',
      confidence: 0.8,
      status: 'Unknown / Needs Review',
      topCategory: 'Cotton MIxed',
    }
  );
  assert.equal(
    predictExperimentalMaterial(classes, [0.6, 0.2, 0.2], 0.65).prediction,
    'Unknown'
  );
  assert.throws(
    () => predictExperimentalMaterial(classes, [0.5], 0.65),
    /invalid classes or probabilities/
  );
});

test('material output presents Cotton, Polyester, or Unknown / Needs Review cleanly', () => {
  assert.equal(getUserFacingMaterialLabel('Cotton'), 'Cotton');
  assert.equal(getUserFacingMaterialLabel('Polyester'), 'Polyester');
  assert.equal(getUserFacingMaterialLabel('Unknown'), 'Unknown / Needs Review');
  assert.equal(getUserFacingMaterialLabel(null), 'Unknown / Needs Review');
  assert.equal(normalizeMaterialCategoryLabel('Cotton MIxed'), 'Cotton Mixed');
  assert.equal(
    formatExperimentalMaterialPrediction('Cotton', 0.81),
    'Cotton (experimental, 81.0% model confidence)'
  );
  assert.equal(
    formatExperimentalMaterialPrediction('Unknown', 0.92, [
      { label: 'Cotton MIxed', probability: 0.92 },
    ]),
    'Unknown / Needs Review (top visual category: Cotton Mixed, 92.0% model confidence)'
  );
  assert.equal(
    formatExperimentalMaterialPrediction(null, null),
    'Unknown / Needs Review'
  );
});

test('inspection status separates candidate detections from negative and inconclusive results', () => {
  assert.equal(deriveInspectionStatus(false, true, 1), 'Unsupported');
  assert.equal(
    deriveInspectionStatus(true, false, 0),
    'Inspection Inconclusive'
  );
  assert.equal(
    deriveInspectionStatus(true, true, 0),
    'No Defect Detected (Not Certified)'
  );
  assert.equal(
    deriveInspectionStatus(true, true, 1),
    'AI Candidate Detections (Not Verified)'
  );
});

test('localization confidence overrides are class-specific and preserve other thresholds', () => {
  const output = new Float32Array(7 * 2100);
  const setPrediction = (
    anchor: number,
    classId: number,
    score: number
  ) => {
    output[anchor] = 160;
    output[2100 + anchor] = 160;
    output[4200 + anchor] = 80;
    output[6300 + anchor] = 80;
    output[(4 + classId) * 2100 + anchor] = score;
  };
  setPrediction(0, 0, 0.3);
  setPrediction(1, 1, 0.234);
  setPrediction(2, 2, 0.34);

  const classes = ['broken_end', 'hole', 'oil_spot'];
  assert.deepEqual(
    parseLocalizationBoxes(
      output,
      [1, 7, 2100],
      320,
      320,
      classes,
      0.35
    ),
    []
  );
  const boxes = parseLocalizationBoxes(
    output,
    [1, 7, 2100],
    320,
    320,
    classes,
    0.35,
    { hole: 0.2 }
  );
  assert.equal(boxes.length, 1);
  assert.equal(boxes[0].label, 'hole');
  assert.equal(boxes[0].confidence, 0.234);
});

test('letterboxed detections map back to original portrait-image coordinates', () => {
  const mapped = mapYoloBoxesToOriginalImage(
    [
      {
        regionNumber: 1,
        label: 'hole',
        confidence: 0.9,
        locationDescription: '',
        sourceType: 'bbox',
        x: 0.375,
        y: 0.25,
        width: 0.25,
        height: 0.5,
      },
    ],
    {
      originalWidth: 500,
      originalHeight: 1000,
      scale: 0.32,
      padX: 240,
      padY: 0,
    },
    640,
    320
  );

  assert.equal(mapped.length, 1);
  assert.deepEqual(
    {
      x: mapped[0].x,
      y: mapped[0].y,
      width: mapped[0].width,
      height: mapped[0].height,
    },
    { x: 0, y: 0.25, width: 1, height: 0.5 }
  );
});

test('defect count summary keeps separate model classes', () => {
  assert.deepEqual(
    countDefectsByLabel([
      { label: 'hole' },
      { label: 'broken_end' },
      { label: 'hole' },
    ]),
    [
      { label: 'broken_end', count: 1 },
      { label: 'hole', count: 2 },
    ]
  );
});

test('defect display names match the inspection labels', () => {
  assert.equal(formatDefectDisplayName('oil_spot'), 'Oil Spot');
  assert.equal(formatDefectDisplayName('hole'), 'Hole');
  assert.equal(formatDefectDisplayName('broken_end'), 'Broken Thread');
});

test('classifier suggestions stay separate from localized detections', () => {
  assert.equal(
    getUnlocalizedClassifierMessage('oil_spot', 0.9, []),
    'Possible Oil Spot — Location Unconfirmed (90.0% classifier confidence).'
  );
  assert.equal(
    getUnlocalizedClassifierMessage('broken_end', 0.7698, [
      { label: 'oil_spot' },
    ]),
    'Possible Broken Thread — Location Unconfirmed (77.0% classifier confidence).'
  );
  assert.equal(
    getUnlocalizedClassifierMessage('hole', 0.073, []),
    null
  );
  assert.equal(
    getUnlocalizedClassifierMessage('oil_spot', 0.9, [
      { label: 'oil_spot' },
    ]),
    null
  );
});

test('defect counts can include zero-count target classes', () => {
  assert.deepEqual(
    countDefectsByLabel([{ label: 'hole' }], true),
    [
      { label: 'broken_end', count: 0 },
      { label: 'hole', count: 1 },
      { label: 'oil_spot', count: 0 },
    ]
  );
});

test('defect coordinate formatter outputs Top, Left, Size, and optional pixel bounds', () => {
  assert.equal(
    formatDefectCoordinates({ x: 0.35, y: 0.24, width: 0.12, height: 0.18 }),
    'Top 24%, Left 35% · Size 12% × 18%'
  );
  assert.equal(
    formatDefectCoordinates(
      { x: 0.25, y: 0.5, width: 0.1, height: 0.2 },
      { width: 800, height: 600 }
    ),
    'Top 50%, Left 25% · Size 10% × 20% (300px, 200px · 80×120px)'
  );
});

test('localization decoder preserves thin elongated broken_end boxes and multiple defects', () => {
  const nmsOutput = new Float32Array(3 * 6);
  // Box 0: thin vertical broken_end thread [x1, y1, x2, y2, score, classId=0]
  nmsOutput.set([100, 20, 108, 220, 0.72, 0], 0);
  // Box 1: oil_spot [x1, y1, x2, y2, score, classId=2]
  nmsOutput.set([200, 180, 264, 244, 0.88, 2], 6);

  const boxes = parseLocalizationBoxes(
    nmsOutput,
    [1, 3, 6],
    320,
    320,
    ['broken_end', 'hole', 'oil_spot'],
    0.35
  );

  assert.equal(boxes.length, 2);
  assert.equal(boxes[0].label, 'oil_spot');
  assert.equal(boxes[0].regionNumber, 1);
  assert.equal(boxes[1].label, 'broken_end');
  assert.equal(boxes[1].regionNumber, 2);
  assert.ok(boxes[1].width < 0.05 && boxes[1].height > 0.5);
});

test('severe poor quality image is blocked at quality gate before defect inference', async () => {
  const darkBuffer = await sharp({
    create: {
      width: 640,
      height: 480,
      channels: 3,
      background: { r: 8, g: 8, b: 8 },
    },
  })
    .jpeg()
    .toBuffer();

  const result = await runSectionInference(
    darkBuffer,
    'TEST-SEC-DARK',
    DEFAULT_CALIBRATION_SETTINGS,
    {
      stopOnQualityGate: false,
      allowSevereQualityOverride: false,
    }
  );

  assert.equal(result.qualityGateTriggered, true);
  assert.equal(result.inference, null);
  assert.equal(result.analysis.qualityMetrics.qualitySeverity, 'severe_failure');
  assert.ok(result.analysis.qualityMetrics.rejectionReasons.length > 0);
});

test('getDefectBoxGeometryMetrics computes explicit Top, Left, Width, Height in percent and pixels', () => {
  const metrics = getDefectBoxGeometryMetrics(
    { x: 0.15, y: 0.25, width: 0.3, height: 0.4 },
    { width: 1000, height: 800 }
  );
  assert.deepEqual(metrics, {
    topPct: 25,
    leftPct: 15,
    widthPct: 30,
    heightPct: 40,
    topPx: 200,
    leftPx: 150,
    widthPx: 300,
    heightPx: 320,
  });
});

test('summarizePerClassVerification tracks true positives, false positives, and missed defects per class', () => {
  const summary = summarizePerClassVerification([
    {
      defectBoxes: [
        {
          regionNumber: 1,
          label: 'broken_end',
          confidence: 0.62,
          locationDescription: 'Center',
          x: 0.2,
          y: 0.2,
          width: 0.05,
          height: 0.4,
        },
      ],
      verification: {
        groundTruth: 'broken_end',
        boxVerdicts: ['match'],
        missedDefects: 1,
        notes: 'Detected primary break, missed faint secondary break',
        verifiedAt: '2026-12-16T08:40:00Z',
      },
    },
    {
      defectBoxes: [
        {
          regionNumber: 1,
          label: 'oil_spot',
          confidence: 0.41,
          locationDescription: 'Upper Left',
          x: 0.1,
          y: 0.1,
          width: 0.12,
          height: 0.12,
        },
      ],
      verification: {
        groundTruth: 'defect_free',
        boxVerdicts: ['false_positive'],
        missedDefects: 0,
        notes: 'False alarm on shadow crease',
        verifiedAt: '2026-12-16T08:41:00Z',
      },
    },
    {
      defectBoxes: [],
      verification: undefined,
    },
  ]);

  assert.equal(summary.unreviewedImages, 1);
  assert.equal(summary.totalPredictedBoxes, 2);
  assert.equal(summary.totalTruePositives, 1);
  assert.equal(summary.totalFalsePositives, 1);
  assert.equal(summary.totalMissedDefects, 1);

  const brokenEndRow = summary.rows.find((r) => r.category === 'broken_end')!;
  assert.equal(brokenEndRow.imagesTested, 1);
  assert.equal(brokenEndRow.truePositives, 1);
  assert.equal(brokenEndRow.missedDefects, 1);

  const defectFreeRow = summary.rows.find((r) => r.category === 'defect_free')!;
  assert.equal(defectFreeRow.imagesTested, 1);
  assert.equal(defectFreeRow.falsePositives, 1);
  assert.equal(defectFreeRow.missedDefects, 0);

  const holeRow = summary.rows.find((r) => r.category === 'hole')!;
  assert.equal(holeRow.imagesTested, 0);
  assert.equal(holeRow.predictedBoxes, 0);
});

test('material OOD gate rejects borderline margin, high entropy, narrow logit margin, and high energy', () => {
  const classes = ['Cotton', 'Cotton MIxed', 'Polyester'];

  // Narrow probability margin (0.66 - 0.34 = 0.32 < 0.40) -> Unknown
  const narrowMargin = evaluateExperimentalMaterial(classes, [0.66, 0.34, 0], 0.65);
  assert.equal(narrowMargin.prediction, 'Unknown');
  assert.equal(narrowMargin.status, 'Unknown / Needs Review');
  assert.equal(narrowMargin.rejectionReason, 'insufficient_probability_margin');

  // High normalized entropy (0.798 > 0.68) despite margin 0.49 -> Unknown
  const highEntropy = evaluateExperimentalMaterial(classes, [0.66, 0.17, 0.17], 0.65);
  assert.equal(highEntropy.prediction, 'Unknown');
  assert.equal(highEntropy.rejectionReason, 'high_prediction_entropy');

  // Narrow raw logit margin (2.0 - 1.2 = 0.8 < 1.0) while confidence/margin/entropy pass -> Unknown
  const weakLogitMargin = evaluateExperimentalMaterial(
    classes,
    [2.0, 1.2, -3.0],
    0.65,
    { rawLogits: [2.0, 1.2, -3.0], temperature: 0.5 }
  );
  assert.equal(weakLogitMargin.prediction, 'Unknown');
  assert.equal(weakLogitMargin.rejectionReason, 'insufficient_logit_margin');

  // High OOD free energy triggers energy rejection even when margin passes
  const highEnergy = evaluateExperimentalMaterial(
    classes,
    [-1.0, -3.5, -4.0],
    0.65,
    { rawLogits: [-1.0, -3.5, -4.0], maxFreeEnergy: 0.5 }
  );
  assert.equal(highEnergy.prediction, 'Unknown');
  assert.equal(highEnergy.rejectionReason, 'high_ood_energy');

  // Clear Cotton raw logits pass all gates
  const clearCotton = evaluateExperimentalMaterial(
    classes,
    [4.0, 0.2, 0.1],
    0.65,
    { rawLogits: [4.0, 0.2, 0.1], maxFreeEnergy: 0.5 }
  );
  assert.equal(clearCotton.prediction, 'Cotton');
  assert.equal(clearCotton.status, 'Experimental Prediction');
  assert.equal(clearCotton.rejectionReason, null);
});

test('localizer decoding prevents sub-threshold oil_spot from masking qualifying hole and supports normalized boxes', () => {
  const output = new Float32Array(7 * 2100);
  // Same anchor 10 has oil_spot=0.33 (<0.35 threshold) AND hole=0.31 (>=0.20 hole threshold)
  output[10] = 160;
  output[2100 + 10] = 160;
  output[4200 + 10] = 64;
  output[6300 + 10] = 64;
  output[4 * 2100 + 10] = 0.05; // broken_end
  output[5 * 2100 + 10] = 0.31; // hole (qualifies)
  output[6 * 2100 + 10] = 0.33; // oil_spot (sub-threshold at 0.35)

  const classes = ['broken_end', 'hole', 'oil_spot'];
  const unmasked = parseLocalizationBoxes(
    output,
    [1, 7, 2100],
    320,
    320,
    classes,
    0.35,
    { hole: 0.2 }
  );
  assert.equal(unmasked.length, 1);
  assert.equal(unmasked[0].label, 'hole');
  assert.equal(unmasked[0].confidence, 0.31);

  // When oil_spot qualifies (>= 0.35) it wins cleanly as before
  output[6 * 2100 + 10] = 0.42;
  const oilWins = parseLocalizationBoxes(
    output,
    [1, 7, 2100],
    320,
    320,
    classes,
    0.35,
    { hole: 0.2 }
  );
  assert.equal(oilWins.length, 1);
  assert.equal(oilWins[0].label, 'oil_spot');

  // Normalized [0, 1] [1, 7, 2100] YOLO output decodes without dividing by input dimensions
  const normOutput = new Float32Array(7 * 2100);
  normOutput[0] = 0.5;
  normOutput[2100] = 0.5;
  normOutput[4200] = 0.2;
  normOutput[6300] = 0.2;
  normOutput[5 * 2100] = 0.85;
  const normBoxes = parseLocalizationBoxes(
    normOutput,
    [1, 7, 2100],
    320,
    320,
    classes,
    0.35
  );
  assert.equal(normBoxes.length, 1);
  assert.equal(normBoxes[0].label, 'hole');
  assert.deepEqual(
    {
      x: normBoxes[0].x,
      y: normBoxes[0].y,
      width: normBoxes[0].width,
      height: normBoxes[0].height,
    },
    { x: 0.4, y: 0.4, width: 0.2, height: 0.2 }
  );
});

test('batch dominant material returns Unknown when Unknown leads or Cotton/Polyester tie', () => {
  const unknownMajority = computeDominantBatchMaterial([
    { materialPrediction: 'Unknown', materialConfidence: 0.5 },
    { materialPrediction: 'Unknown', materialConfidence: 0.45 },
    { materialPrediction: 'Cotton', materialConfidence: 0.85 },
  ]);
  assert.equal(unknownMajority.material, 'Unknown');

  const tie = computeDominantBatchMaterial([
    { materialPrediction: 'Cotton', materialConfidence: 0.8 },
    { materialPrediction: 'Polyester', materialConfidence: 0.82 },
  ]);
  assert.equal(tie.material, 'Unknown');

  const clearCotton = computeDominantBatchMaterial([
    { materialPrediction: 'Cotton', materialConfidence: 0.84 },
    { materialPrediction: 'Cotton', materialConfidence: 0.88 },
    { materialPrediction: 'Unknown', materialConfidence: 0.52 },
  ]);
  assert.equal(clearCotton.material, 'Cotton');
  assert.ok(Math.abs((clearCotton.confidence || 0) - 0.86) < 1e-6);
});

test('extractUploadFilename strips cache-busting query strings safely', () => {
  assert.equal(
    extractUploadFilename('/api/uploads/SEC-1234_annotated.png?v=1734412800000'),
    'SEC-1234_annotated.png'
  );
  assert.equal(extractUploadFilename('/api/uploads/SEC-1234.jpg'), 'SEC-1234.jpg');
  assert.equal(extractUploadFilename(null), null);
});

test('fabric color estimator classifies cloth shades and trims deep shadow pixels under uneven lighting', () => {
  assert.equal(classifyRgbToColorName(235, 236, 238), 'White / Off-White');
  assert.equal(classifyRgbToColorName(35, 70, 145), 'Blue');
  assert.equal(classifyRgbToColorName(175, 45, 50), 'Red');

  // Create a 20x20 RGB buffer where left half is shadowed and right half is lit off-white fabric
  const w = 20;
  const h = 20;
  const rgb = new Uint8Array(w * h * 3);
  for (let row = 0; row < h; row++) {
    for (let col = 0; col < w; col++) {
      const off = (row * w + col) * 3;
      if (col < 8) {
        rgb[off] = 20;
        rgb[off + 1] = 20;
        rgb[off + 2] = 22;
      } else {
        rgb[off] = 225;
        rgb[off + 1] = 224;
        rgb[off + 2] = 220;
      }
    }
  }
  const color = estimateFabricColorFromRgbBuffer(rgb, w, h, true);
  assert.equal(color.name, 'White / Off-White');
  assert.ok(color.rgb[0] >= 200);
});

test('summarizeDefectChecks reports Holes, Oil Spots, and Broken Threads clearly without inventing boxes', () => {
  const checks = summarizeDefectChecks(
    {
      defectCategory: 'oil_spot',
      confidence: 0.84,
      classProbabilities: [
        { label: 'oil_spot', probability: 0.84 },
        { label: 'hole', probability: 0.1 },
        { label: 'broken_end', probability: 0.06 },
      ],
      defectBoxes: [],
      localizationMode: 'pending',
      status: 'Unsupported',
    },
    0.65
  );
  assert.equal(checks.length, 3);
  const oil = checks.find((c) => c.label === 'oil_spot')!;
  const hole = checks.find((c) => c.label === 'hole')!;
  assert.equal(oil.flagged, true);
  assert.match(oil.statusText, /Possible \(84%, location unconfirmed\)/);
  assert.equal(hole.flagged, false);
  assert.equal(hole.statusText, 'None detected (not certified)');
});

test('visual defect parser normalizes Stain, Hole, Broken Thread, and Oil Spot and clamps coordinates', () => {
  assert.equal(normalizeVisualDefectLabel('Stain'), 'stain');
  assert.equal(normalizeVisualDefectLabel('Oil Stain'), 'oil_spot');
  assert.equal(normalizeVisualDefectLabel('Broken Thread'), 'broken_end');
  assert.equal(normalizeVisualDefectLabel('Hole'), 'hole');

  const parsed = parseVisualInspectionJson(
    JSON.stringify({
      findings: [
        {
          label: 'oil_spot',
          confidence: 0.88,
          ymin: 120,
          xmin: 240,
          ymax: 320,
          xmax: 440,
          reason: 'Circular dark oil mark on weave',
        },
        {
          label: 'stain',
          confidence: 81,
          ymin: -20,
          xmin: 600,
          ymax: 150,
          xmax: 1050,
          reason: 'Brownish surface stain near right edge',
        },
      ],
      materialAssessment: 'Cotton',
      summary: 'Oil Spot and Stain detected.',
      modelDiagnosticNote: 'ONNX localizer weights missing on server.',
    })
  );

  assert.equal(parsed.findings.length, 2);
  assert.equal(parsed.findings[0].displayName, 'Oil Spot');
  assert.equal(parsed.findings[0].x, 0.24);
  assert.equal(parsed.findings[0].y, 0.12);
  assert.equal(parsed.findings[1].displayName, 'Stain');
  assert.equal(parsed.findings[1].confidence, 0.81);
  assert.ok(parsed.findings[1].y >= 0 && parsed.findings[1].x + parsed.findings[1].width <= 1);
  assert.equal(parsed.materialAssessment, 'Cotton');
});




