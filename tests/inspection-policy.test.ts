import assert from 'node:assert/strict';
import test from 'node:test';
import {
  deriveInspectionStatus,
  mapYoloBoxesToOriginalImage,
  parseLocalizationBoxes,
  predictExperimentalMaterial,
} from '../server/onnxEngine.ts';
import {
  countDefectsByLabel,
  formatDefectDisplayName,
  getUnlocalizedClassifierMessage,
} from '../src/utils/defects.ts';
import { formatExperimentalMaterialPrediction } from '../src/utils/material.ts';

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

test('material output presents confidence as an experimental model score', () => {
  assert.equal(
    formatExperimentalMaterialPrediction('Cotton', 0.81),
    'Cotton (experimental, 81.0% model confidence)'
  );
  assert.equal(
    formatExperimentalMaterialPrediction('Unknown', 0.92, [
      { label: 'Cotton MIxed', probability: 0.92 },
    ]),
    'Unknown (top visual category: Cotton MIxed, 92.0% model confidence)'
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
    'Possible Oil Spot — location not confirmed (90.0% classifier confidence).'
  );
  assert.equal(
    getUnlocalizedClassifierMessage('broken_end', 0.7698, [
      { label: 'oil_spot' },
    ]),
    'Possible Broken Thread — location not confirmed (77.0% classifier confidence).'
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
