
import fs from 'fs';
import os from 'os';
import * as ort from 'onnxruntime-node';
import sharp, { type OverlayOptions } from 'sharp';
import type {
  BenchmarkResult,
  CalibrationSettings,
  ClassProbability,
  DefectBox,
  InspectionStageEvent,
  InspectionStageId,
  InspectionStageState,
  MaterialStatus,
  ModelMetadata,
  ModelSlotId,
  ProcessingTimings,
  SectionStatus,
} from '../src/types/inspection.ts';
import {
  analyzeAndPreprocessImage,
  applySafeIlluminationCorrection,
} from './imageAnalyzer.ts';
import { MODELS_DIR, UPLOADS_DIR, resolveSafePath } from './storage.ts';

interface ModelSpec {
  id: ModelSlotId;
  filename: string;
  title: string;
  defaultArchitecture: string;
  defaultPreprocessing: string;
  purpose: string;
  requirements: string[];
}

export const MODEL_SPECS: ModelSpec[] = [
  {
    id: 'defect_classifier_cond',
    filename: 'defect_classifier_cond.onnx',
    title: 'Condition-Aware Defect Classifier',
    defaultArchitecture: 'MobileNetV2 / MobileNetV3Small / EfficientNet-B0',
    defaultPreprocessing:
      'RGB resize to model dimensions; float32 NCHW; ImageNet mean/std normalization.',
    purpose:
      'Returns a defect-class prediction only; it has no validated normal-fabric class and does not certify defect presence.',
    requirements: [
      'Labelled fabric defect dataset organized by class folders.',
      'Run python ml/prepare_dataset.py followed by python ml/train_classifier.py to train and export defect_classifier_cond.onnx.',
      'Upload a compatible versioned ONNX candidate and matching metadata, test it with a real image, then explicitly promote it.',
    ],
  },
  {
    id: 'defect_localizer',
    filename: 'defect_localizer_finetuned.onnx',
    title: 'Textile Defect Localizer',
    defaultArchitecture: 'YOLOv8n',
    defaultPreprocessing:
      'RGB letterbox to model dimensions with pad value 114; float32 NCHW; scale [0,1].',
    purpose:
      'Detects spatial bounding boxes or pixel segmentation masks of visible defects on fabric sections.',
    requirements: [
      'Requires object-level bounding-box or pixel segmentation annotations.',
      'Supports ONNX detection tensors ([1,N,6], [1,4+C,N], [1,N,4+C]) and semantic segmentation tensors ([1,C,H,W]).',
      'Run python ml/train_localizer.py once annotated data is prepared.',
    ],
  },
  {
    id: 'material_classifier',
    filename: 'material_classifier.onnx',
    title: 'Fabric Material Classifier',
    defaultArchitecture: 'MobileNetV3Small',
    defaultPreprocessing:
      'RGB resize to model dimensions; float32 NCHW; ImageNet mean/std normalization.',
    purpose:
      'Classifies visual fabric categories. It does not independently verify chemical fibre composition.',
    requirements: [
      'TextileClass-7 folder labels support experimental visual-category prediction only.',
      'Run python ml/train_material.py to train and export material_classifier.onnx.',
      'Material output is experimental and must not be presented as verified fiber composition.',
    ],
  },
];

interface ModelSidecarMeta {
  architecture?: string;
  classes?: string[];
  inputSize?: [number, number];
  confidenceThreshold?: number;
  classConfidenceThresholds?: Record<string, number>;
  normalClassNames?: string[];
  parameterCount?: number;
  temperature?: number;
  minProbabilityMargin?: number;
  maxNormalizedEntropy?: number;
  minLogitMargin?: number;
  maxFreeEnergy?: number;
  oodCalibrated?: boolean;
}

export interface ExperimentalMaterialPrediction {
  prediction: 'Cotton' | 'Polyester' | 'Unknown';
  confidence: number;
  status: MaterialStatus;
  topCategory: string;
}

export type MaterialRejectionReason =
  | 'below_confidence_threshold'
  | 'insufficient_probability_margin'
  | 'high_prediction_entropy'
  | 'insufficient_logit_margin'
  | 'high_ood_energy'
  | 'unsupported_category';

export interface ExperimentalMaterialDiagnostics extends ExperimentalMaterialPrediction {
  probabilities: number[];
  probabilityMargin: number;
  normalizedEntropy: number;
  logitMargin: number | null;
  freeEnergy: number | null;
  temperatureApplied: number;
  rejectionReason: MaterialRejectionReason | null;
}

export interface MaterialOodGateOptions {
  rawLogits?: Float32Array | number[];
  temperature?: number;
  minProbabilityMargin?: number;
  maxNormalizedEntropy?: number;
  minLogitMargin?: number;
  maxFreeEnergy?: number;
}

export const DEFAULT_MATERIAL_TEMPERATURE = 1.5;
export const DEFAULT_MIN_PROBABILITY_MARGIN = 0.4;
export const DEFAULT_MAX_NORMALIZED_ENTROPY = 0.68;
export const DEFAULT_MIN_LOGIT_MARGIN = 1.0;

export function looksLikeProbabilityDistribution(
  values: Float32Array | number[]
): boolean {
  const arr = Array.from(values);
  if (arr.length === 0) return false;
  const sumRaw = arr.reduce((a, b) => a + b, 0);
  const allProb = arr.every((v) => Number.isFinite(v) && v >= 0 && v <= 1);
  return allProb && Math.abs(sumRaw - 1) < 0.02;
}

export function softmaxWithTemperature(
  logits: Float32Array | number[],
  temperature = 1.0
): number[] {
  const arr = Array.from(logits);
  if (arr.length === 0) return [];
  if (looksLikeProbabilityDistribution(arr)) return arr;

  const safeTemp = Number.isFinite(temperature) && temperature > 0 ? temperature : 1.0;
  const scaled = arr.map((v) => v / safeTemp);
  const maxVal = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - maxVal));
  const sumExp = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sumExp);
}

export function computeNormalizedEntropy(probabilities: readonly number[]): number {
  if (probabilities.length <= 1) return 0;
  let entropy = 0;
  for (const p of probabilities) {
    if (p > 1e-12) {
      entropy -= p * Math.log(p);
    }
  }
  const maxEntropy = Math.log(probabilities.length);
  return maxEntropy > 0 ? Math.min(1, Math.max(0, entropy / maxEntropy)) : 0;
}

export function evaluateExperimentalMaterial(
  classes: string[],
  scoresOrProbabilities: Float32Array | number[],
  confidenceThreshold: number,
  options: MaterialOodGateOptions = {}
): ExperimentalMaterialDiagnostics {
  const rawInput = options.rawLogits
    ? Array.from(options.rawLogits)
    : Array.from(scoresOrProbabilities);

  const inputAreProbabilities = looksLikeProbabilityDistribution(rawInput);
  const temperature =
    options.temperature !== undefined
      ? options.temperature
      : inputAreProbabilities
        ? 1.0
        : DEFAULT_MATERIAL_TEMPERATURE;

  const probabilities = inputAreProbabilities
    ? rawInput
    : softmaxWithTemperature(rawInput, temperature);

  if (
    classes.length === 0 ||
    classes.length !== probabilities.length ||
    !Number.isFinite(confidenceThreshold) ||
    confidenceThreshold < 0 ||
    confidenceThreshold > 1 ||
    probabilities.some(
      (probability) =>
        !Number.isFinite(probability) || probability < 0 || probability > 1
    )
  ) {
    throw new Error('Material classifier returned invalid classes or probabilities.');
  }

  const sortedProbIndices = probabilities
    .map((p, index) => ({ p, index }))
    .sort((a, b) => b.p - a.p);

  const topIndex = sortedProbIndices[0].index;
  const secondProb = sortedProbIndices[1]?.p ?? 0;
  const topCategory = classes[topIndex].trim();
  const normalizedCategory = topCategory.toLowerCase();
  const confidence = probabilities[topIndex];
  const probabilityMargin = Number((confidence - secondProb).toFixed(6));
  const normalizedEntropy = Number(
    computeNormalizedEntropy(probabilities).toFixed(6)
  );

  let logitMargin: number | null = null;
  let freeEnergy: number | null = null;
  if (!inputAreProbabilities && rawInput.length > 0) {
    const sortedLogits = [...rawInput].sort((a, b) => b - a);
    logitMargin = Number(
      ((sortedLogits[0] ?? 0) - (sortedLogits[1] ?? sortedLogits[0] ?? 0)).toFixed(6)
    );
    const maxLogit = sortedLogits[0];
    const logSumExp =
      maxLogit +
      Math.log(
        rawInput.reduce((sum, v) => sum + Math.exp(v - maxLogit), 0)
      );
    freeEnergy = Number((-logSumExp).toFixed(6));
  }

  const minProbabilityMargin =
    options.minProbabilityMargin ?? DEFAULT_MIN_PROBABILITY_MARGIN;
  const maxNormalizedEntropy =
    options.maxNormalizedEntropy ?? DEFAULT_MAX_NORMALIZED_ENTROPY;
  const minLogitMargin =
    options.minLogitMargin ?? DEFAULT_MIN_LOGIT_MARGIN;
  const maxFreeEnergy = options.maxFreeEnergy;

  let rejectionReason: MaterialRejectionReason | null = null;
  if (normalizedCategory !== 'cotton' && normalizedCategory !== 'polyester') {
    rejectionReason = 'unsupported_category';
  } else if (confidence < confidenceThreshold) {
    rejectionReason = 'below_confidence_threshold';
  } else if (probabilityMargin < minProbabilityMargin) {
    rejectionReason = 'insufficient_probability_margin';
  } else if (normalizedEntropy > maxNormalizedEntropy) {
    rejectionReason = 'high_prediction_entropy';
  } else if (logitMargin !== null && logitMargin < minLogitMargin) {
    rejectionReason = 'insufficient_logit_margin';
  } else if (
    freeEnergy !== null &&
    maxFreeEnergy !== undefined &&
    Number.isFinite(maxFreeEnergy) &&
    freeEnergy > maxFreeEnergy
  ) {
    rejectionReason = 'high_ood_energy';
  }

  if (rejectionReason === null) {
    return {
      prediction: normalizedCategory === 'cotton' ? 'Cotton' : 'Polyester',
      confidence,
      status: 'Experimental Prediction',
      topCategory,
      probabilities,
      probabilityMargin,
      normalizedEntropy,
      logitMargin,
      freeEnergy,
      temperatureApplied: temperature,
      rejectionReason: null,
    };
  }

  return {
    prediction: 'Unknown',
    confidence,
    status: 'Unknown / Needs Review',
    topCategory,
    probabilities,
    probabilityMargin,
    normalizedEntropy,
    logitMargin,
    freeEnergy,
    temperatureApplied: temperature,
    rejectionReason,
  };
}

export function predictExperimentalMaterial(
  classes: string[],
  probabilities: number[],
  confidenceThreshold: number,
  options: MaterialOodGateOptions = {}
): ExperimentalMaterialPrediction {
  const result = evaluateExperimentalMaterial(
    classes,
    probabilities,
    confidenceThreshold,
    options
  );
  return {
    prediction: result.prediction,
    confidence: result.confidence,
    status: result.status,
    topCategory: result.topCategory,
  };
}

interface CachedSessionEntry {
  session: ort.InferenceSession;
  meta: ModelMetadata;
  sidecar: ModelSidecarMeta;
  inputHeight: number;
  inputWidth: number;
  inputLayout: 'NCHW' | 'NHWC' | 'Unknown';
}

interface RuntimeTelemetry {
  lastInferenceStatus: 'Not Run' | 'Inference Successful' | 'Inference Failed';
  lastInferenceAt: string | null;
  lastError: string | null;
}

const sessionCache = new Map<ModelSlotId, CachedSessionEntry>();
const metadataCache = new Map<ModelSlotId, ModelMetadata>();
const telemetryCache = new Map<ModelSlotId, RuntimeTelemetry>();
let initialized = false;

function getTelemetry(id: ModelSlotId): RuntimeTelemetry {
  return telemetryCache.get(id) || {
    lastInferenceStatus: 'Not Run',
    lastInferenceAt: null,
    lastError: null,
  };
}

function recordTelemetry(
  id: ModelSlotId,
  status: 'Inference Successful' | 'Inference Failed',
  error: string | null = null
): void {
  const next: RuntimeTelemetry = {
    lastInferenceStatus: status,
    lastInferenceAt: new Date().toISOString(),
    lastError: error,
  };

  telemetryCache.set(id, next);

  const existing = metadataCache.get(id);
  if (existing) {
    Object.assign(existing, next);
    existing.realInferenceStatus =
      status === 'Inference Successful' ? 'Succeeded' : 'Failed';
  }
}

function readSidecarMeta(onnxFilename: string): ModelSidecarMeta {
  const metaName = onnxFilename.replace(/\.onnx$/i, '.meta.json');

  const metaPath = resolveSafePath(MODELS_DIR, metaName);
  if (!fs.existsSync(metaPath)) return {};
  const parsed: unknown = JSON.parse(fs.readFileSync(metaPath, 'utf-8'));
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error(`Invalid model metadata: ${metaName} must contain a JSON object.`);
  }
  return parsed as ModelSidecarMeta;
}

function validateCandidateClassOrder(
  spec: ModelSpec,
  candidateSidecar: ModelSidecarMeta
): void {
  const activeClasses = readSidecarMeta(spec.filename).classes;
  const candidateClasses = candidateSidecar.classes;
  if (!Array.isArray(activeClasses) || activeClasses.length === 0) {
    throw new Error(
      `${spec.filename} has no registered class mapping to validate candidate class IDs against.`
    );
  }
  if (!Array.isArray(candidateClasses) || candidateClasses.length !== activeClasses.length) {
    throw new Error(
      `Candidate class count does not match the registered ${activeClasses.length}-class mapping.`
    );
  }
  for (let classId = 0; classId < activeClasses.length; classId++) {
    if (candidateClasses[classId] !== activeClasses[classId]) {
      throw new Error(
        `Candidate class ID ${classId} is "${candidateClasses[classId]}"; expected "${activeClasses[classId]}". Class order must not be changed.`
      );
    }
  }
}

function extractDimensions(
  session: ort.InferenceSession,
  spec: ModelSpec,
  sidecar: ModelSidecarMeta
): {
  dims: (number | string)[];
  inputName: string | null;
  inputLayout: 'NCHW' | 'NHWC' | 'Unknown';
  outputDimensions: Record<string, (number | string)[]>;
  h: number;
  w: number;
} {
  const inputName = session.inputNames[0] || null;
  if (!inputName || session.inputNames.length !== 1) {
    throw new Error(`${spec.filename} must have exactly one input tensor.`);
  }
  if (session.outputNames.length !== 1) {
    throw new Error(`${spec.filename} must have exactly one output tensor.`);
  }

  const classes = sidecar.classes;
  if (
    !Array.isArray(classes) ||
    classes.length === 0 ||
    classes.some((name) => typeof name !== 'string' || name.trim().length === 0) ||
    new Set(classes).size !== classes.length
  ) {
    throw new Error(`${spec.filename} requires a non-empty, unique classes array in its sidecar.`);
  }
  if (
    !Array.isArray(sidecar.inputSize) ||
    sidecar.inputSize.length !== 2 ||
    !sidecar.inputSize.every((dim) => Number.isInteger(dim) && dim > 0)
  ) {
    throw new Error(`${spec.filename} requires positive integer inputSize metadata [height, width].`);
  }

  const inputMetadata = session.inputMetadata[0];
  if (!inputMetadata?.isTensor || inputMetadata.type !== 'float32') {
    throw new Error(`${spec.filename} input must be a float32 tensor.`);
  }

  const dims = [...inputMetadata.shape];
  if (
    dims.length !== 4 ||
    (typeof dims[0] === 'number' && dims[0] !== 1)
  ) {
    throw new Error(`${spec.filename} input must have a 4D shape with batch size 1 or dynamic batch.`);
  }

  let inputLayout: 'NCHW' | 'NHWC';
  let h: number;
  let w: number;
  if (dims[1] === 3 && typeof dims[2] === 'number' && typeof dims[3] === 'number') {
    inputLayout = 'NCHW';
    h = dims[2];
    w = dims[3];
  } else if (dims[3] === 3 && typeof dims[1] === 'number' && typeof dims[2] === 'number') {
    inputLayout = 'NHWC';
    h = dims[1];
    w = dims[2];
  } else {
    throw new Error(`${spec.filename} must declare a 3-channel NCHW or NHWC input shape.`);
  }
  if (
    h < 1 ||
    w < 1 ||
    sidecar.inputSize[0] !== h ||
    sidecar.inputSize[1] !== w
  ) {
    throw new Error(
      `${spec.filename} sidecar inputSize [${sidecar.inputSize.join(', ')}] does not match ONNX input ${h}x${w}.`
    );
  }

  const outputDimensions: Record<string, (number | string)[]> = {};
  const outputMetadata = session.outputMetadata[0];
  if (!outputMetadata?.isTensor || outputMetadata.type !== 'float32') {
    throw new Error(`${spec.filename} output must be a float32 tensor.`);
  }
  const outputShape = [...outputMetadata.shape];
  outputDimensions[session.outputNames[0]] = outputShape;
  if (typeof outputShape[0] === 'number' && outputShape[0] !== 1) {
    throw new Error(`${spec.filename} output must have batch size 1 or dynamic batch.`);
  }

  if (spec.id === 'defect_localizer') {
    const classChannelCount = classes.length + 4;
    const isNmsOutput =
      outputShape.length === 3 &&
      outputShape[2] === 6 &&
      typeof outputShape[1] === 'number' &&
      outputShape[1] > 0;
    const isYoloOutput =
      outputShape.length === 3 &&
      ((outputShape[1] === classChannelCount &&
        typeof outputShape[2] === 'number' &&
        outputShape[2] > classChannelCount) ||
        (outputShape[2] === classChannelCount &&
          typeof outputShape[1] === 'number' &&
          outputShape[1] > classChannelCount));
    const isSegmentationOutput =
      outputShape.length === 4 &&
      (outputShape[1] === classes.length || outputShape[1] === 1) &&
      typeof outputShape[2] === 'number' &&
      typeof outputShape[3] === 'number' &&
      outputShape[2] >= 16 &&
      outputShape[3] >= 16;
    if (!isNmsOutput && !isYoloOutput && !isSegmentationOutput) {
      throw new Error(
        `${spec.filename} output shape [${outputShape.join(', ')}] is incompatible with ${classes.length} sidecar classes.`
      );
    }
  } else if (
    outputShape.length !== 2 ||
    outputShape[1] !== classes.length
  ) {
    throw new Error(
      `${spec.filename} output class dimension does not match the ${classes.length} sidecar classes.`
    );
  }

  return {
    dims,
    inputName,
    inputLayout,
    outputDimensions,
    h,
    w,
  };
}

function createInputTensor(
  tensorNCHW: Float32Array,
  h: number,
  w: number,
  layout: 'NCHW' | 'NHWC' | 'Unknown'
): ort.Tensor {
  const expectedLength = 3 * h * w;

  if (tensorNCHW.length !== expectedLength) {
    throw new Error(
      `Invalid input tensor length. Expected ${expectedLength}, received ${tensorNCHW.length}.`
    );
  }

  if (layout === 'NHWC') {
    const plane = h * w;
    const nhwc = new Float32Array(3 * plane);

    for (let i = 0; i < plane; i++) {
      nhwc[i * 3] = tensorNCHW[i];
      nhwc[i * 3 + 1] = tensorNCHW[plane + i];
      nhwc[i * 3 + 2] = tensorNCHW[2 * plane + i];
    }

    return new ort.Tensor('float32', nhwc, [1, h, w, 3]);
  }

  return new ort.Tensor('float32', tensorNCHW, [1, 3, h, w]);
}

async function runSampleInference(
  entry: CachedSessionEntry,
  modelId: ModelSlotId,
  imageBuffer: Buffer
): Promise<{
  inputTensor: ort.Tensor;
  outputShapes: Record<string, number[]>;
  latencyMs: number;
  predictionSummary: string;
}> {
  const inputName = entry.session.inputNames[0];
  if (!inputName) throw new Error('Model has no input tensor name.');

  let inputTensor: ort.Tensor;
  if (modelId === 'defect_localizer') {
    inputTensor = (await createYoloInputFromImage(
      imageBuffer,
      entry.inputWidth,
      entry.inputHeight,
      entry.inputLayout
    )).tensor;
  } else {
    const tensorData = await createNormalizedImageTensor(
      imageBuffer,
      entry.inputWidth,
      entry.inputHeight
    );
    inputTensor = createInputTensor(
      tensorData,
      entry.inputHeight,
      entry.inputWidth,
      entry.inputLayout
    );
  }

  const t0 = process.hrtime.bigint();
  const outMap = await entry.session.run({ [inputName]: inputTensor });
  const latencyMs = Number(
    (Number(process.hrtime.bigint() - t0) / 1e6).toFixed(2)
  );
  const outputShapes: Record<string, number[]> = {};
  for (const outName of entry.session.outputNames) {
    const output = outMap[outName];
    if (!output) throw new Error(`Model returned no output for "${outName}".`);
    outputShapes[outName] = [...output.dims];
  }

  const output = outMap[entry.session.outputNames[0]];
  if (!output) throw new Error('Model returned no output tensor.');
  let predictionSummary: string;
  if (modelId === 'defect_localizer') {
    const classes = entry.sidecar.classes || [];
    let boxCount: number;
    if (output.dims.length === 4) {
      const result = await parseSegmentationOutput(
        output.data as Float32Array,
        output.dims,
        classes,
        entry.sidecar.confidenceThreshold ?? 0.35
      );
      boxCount = result.boxes.length;
    } else {
      boxCount = parseLocalizationBoxes(
        output.data as Float32Array,
        output.dims,
        entry.inputWidth,
        entry.inputHeight,
        classes,
        entry.sidecar.confidenceThreshold ?? 0.35,
        entry.sidecar.classConfidenceThresholds
      ).length;
    }
    predictionSummary = `Sample image produced ${boxCount} localized model detection(s). This is not an accuracy evaluation.`;
  } else {
    const classes = entry.sidecar.classes || [];
    const rawOutput = output.data as Float32Array;
    if (rawOutput.length !== classes.length) {
      throw new Error(
        `Output class count ${rawOutput.length} does not match metadata class count ${classes.length}.`
      );
    }
    if (modelId === 'material_classifier') {
      const matResult = evaluateExperimentalMaterial(
        classes,
        rawOutput,
        entry.sidecar.confidenceThreshold ?? 0.65,
        {
          rawLogits: rawOutput,
          temperature: entry.sidecar.temperature,
          minProbabilityMargin: entry.sidecar.minProbabilityMargin,
          maxNormalizedEntropy: entry.sidecar.maxNormalizedEntropy,
          minLogitMargin: entry.sidecar.minLogitMargin,
          maxFreeEnergy: entry.sidecar.maxFreeEnergy,
        }
      );
      predictionSummary =
        matResult.prediction === 'Unknown'
          ? `Sample output: Unknown / Needs Review (top category: ${matResult.topCategory} ${(matResult.confidence * 100).toFixed(1)}%, reason: ${matResult.rejectionReason}). OOD accuracy not independently validated.`
          : `Sample output: ${matResult.prediction} (${(matResult.confidence * 100).toFixed(1)}%). Experimental visual category only; OOD accuracy not independently validated.`;
    } else {
      const probabilities = softmax(rawOutput);
      const topIndex = probabilities.reduce(
        (best, probability, index) =>
          probability > probabilities[best] ? index : best,
        0
      );
      predictionSummary =
        `Sample output: ${classes[topIndex]} (${(probabilities[topIndex] * 100).toFixed(1)}%). This is not an accuracy evaluation.`;
    }
  }

  return {
    inputTensor,
    outputShapes,
    latencyMs,
    predictionSummary,
  };
}

/**
 * Creates an RGB ImageNet-normalized NCHW tensor at the exact dimensions
 * required by a classifier model.
 *
 * This supports rectangular model inputs as well as square inputs.
 */
async function createNormalizedImageTensor(
  imageBuffer: Buffer,
  targetWidth: number,
  targetHeight: number
): Promise<Float32Array> {
  if (
    !Number.isInteger(targetWidth) ||
    !Number.isInteger(targetHeight) ||
    targetWidth < 1 ||
    targetHeight < 1
  ) {
    throw new Error(
      `Invalid model input dimensions: ${targetWidth}x${targetHeight}.`
    );
  }

  const { data, info } = await sharp(imageBuffer, { failOn: 'error' })
    .rotate()
    .resize(targetWidth, targetHeight, {
      fit: 'fill',
      kernel: sharp.kernel.linear,
    })
    .toColourspace('srgb')
    .removeAlpha()
    .raw()
    .toBuffer({ resolveWithObject: true });

  if (
    info.width !== targetWidth ||
    info.height !== targetHeight ||
    info.channels !== 3
  ) {
    throw new Error(
      `Invalid classifier preprocessing output: ${info.width}x${info.height}, channels=${info.channels}.`
    );
  }

  const plane = targetWidth * targetHeight;

  if (data.length !== plane * 3) {
    throw new Error(
      `Invalid RGB buffer length. Expected ${plane * 3}, received ${data.length}.`
    );
  }

  const tensor = new Float32Array(3 * plane);

  const mean = [0.485, 0.456, 0.406];
  const std = [0.229, 0.224, 0.225];

  for (let i = 0; i < plane; i++) {
    const offset = i * 3;

    tensor[i] = (data[offset] / 255 - mean[0]) / std[0];
    tensor[plane + i] =
      (data[offset + 1] / 255 - mean[1]) / std[1];
    tensor[2 * plane + i] =
      (data[offset + 2] / 255 - mean[2]) / std[2];
  }

  return tensor;
}

export interface YoloImageGeometry {
  originalWidth: number;
  originalHeight: number;
  scale: number;
  padX: number;
  padY: number;
}

interface YoloPreprocessResult extends YoloImageGeometry {
  tensor: ort.Tensor;
  resizedWidth: number;
  resizedHeight: number;
}

async function createYoloInputFromImage(
  imageBuffer: Buffer,
  inputWidth: number,
  inputHeight: number,
  layout: 'NCHW' | 'NHWC' | 'Unknown'
): Promise<YoloPreprocessResult> {
  const orientedBuffer = await sharp(imageBuffer, { failOn: 'error' })
    .rotate()
    .toBuffer();

  const originalMeta = await sharp(orientedBuffer).metadata();
  const originalWidth = originalMeta.width || 0;
  const originalHeight = originalMeta.height || 0;

  if (!originalWidth || !originalHeight) {
    throw new Error('Unable to read original image dimensions for YOLO.');
  }

  const scale = Math.min(
    inputWidth / originalWidth,
    inputHeight / originalHeight
  );

  const resizedWidth = Math.max(
    1,
    Math.min(inputWidth, Math.round(originalWidth * scale))
  );

  const resizedHeight = Math.max(
    1,
    Math.min(inputHeight, Math.round(originalHeight * scale))
  );

  const padX = Math.floor((inputWidth - resizedWidth) / 2);
  const padY = Math.floor((inputHeight - resizedHeight) / 2);
  const right = inputWidth - resizedWidth - padX;
  const bottom = inputHeight - resizedHeight - padY;

  const { data, info } = await sharp(orientedBuffer, { failOn: 'error' })
    .removeAlpha()
    .toColourspace('srgb')
    .resize(resizedWidth, resizedHeight, {
      fit: 'fill',
      kernel: sharp.kernel.linear,
    })
    .extend({
      top: padY,
      bottom,
      left: padX,
      right,
      background: { r: 114, g: 114, b: 114 },
    })
    .raw()
    .toBuffer({ resolveWithObject: true });

  if (
    info.width !== inputWidth ||
    info.height !== inputHeight ||
    info.channels !== 3
  ) {
    throw new Error(
      `Invalid YOLO image dimensions: ${info.width}x${info.height}, channels=${info.channels}.`
    );
  }

  const plane = inputWidth * inputHeight;
  const yoloNCHW = new Float32Array(3 * plane);

  for (let i = 0; i < plane; i++) {
    yoloNCHW[i] = data[i * 3] / 255;
    yoloNCHW[plane + i] = data[i * 3 + 1] / 255;
    yoloNCHW[2 * plane + i] = data[i * 3 + 2] / 255;
  }

  return {
    tensor: createInputTensor(yoloNCHW, inputHeight, inputWidth, layout),
    originalWidth,
    originalHeight,
    resizedWidth,
    resizedHeight,
    scale,
    padX,
    padY,
  };
}

export async function initializeModels(
  forceReload = false
): Promise<ModelMetadata[]> {
  if (initialized && !forceReload) {
    return MODEL_SPECS.map((spec) => {
      const m = metadataCache.get(spec.id)!;
      return { ...m, ...getTelemetry(spec.id) };
    }).filter(Boolean);
  }

  if (forceReload) {
    for (const entry of sessionCache.values()) {
      try {
        await entry.session.release();
      } catch {
        // Ignore release errors.
      }
    }

    sessionCache.clear();
    metadataCache.clear();
    initialized = false;
  }

  if (!fs.existsSync(MODELS_DIR)) {
    fs.mkdirSync(MODELS_DIR, { recursive: true });
  }

  const results: ModelMetadata[] = [];
  const cpuThreads = Math.max(1, Math.min(4, os.cpus().length));

  for (const spec of MODEL_SPECS) {
    const filePath = resolveSafePath(MODELS_DIR, spec.filename);
    const exists = fs.existsSync(filePath);
    let sidecar: ModelSidecarMeta = {};
    let sidecarError: string | null = null;
    try {
      sidecar = readSidecarMeta(spec.filename);
    } catch (err) {
      sidecarError = err instanceof Error
        ? err.message
        : 'Failed to read model metadata.';
    }
    const tel = getTelemetry(spec.id);

    if (!exists) {
      telemetryCache.delete(spec.id);

      const meta: ModelMetadata = {
        id: spec.id,
        filename: spec.filename,
        title: spec.title,
        purpose: spec.purpose,
        architecture: sidecar.architecture || spec.defaultArchitecture,
        format: 'ONNX',
        location: `models/${spec.filename}`,
        exists: false,
        loaded: false,
        fileStatus: 'Missing',
        loadStatus: 'Not Loaded',
        structuralStatus: 'Not Checked',
        realInferenceStatus: 'Not Tested',
        accuracyStatus: 'Not Independently Evaluated',
        sizeBytes: null,
        parameterCount: typeof sidecar.parameterCount === 'number'
          ? sidecar.parameterCount
          : null,
        inputDimensions: null,
        inputName: null,
        inputLayout: 'Unknown',
        outputNames: [],
        outputDimensions: {},
        preprocessingRequirements: spec.defaultPreprocessing,
        classMapping: (sidecar.classes || []).map((name, id) => ({ id, name })),
        expectedClasses: sidecar.classes || [],
        supportedClasses: sidecar.classes || [],
        trainingStatus: 'Missing / Not Trained',
        validationStatus: 'Pending',
        integrationStatus: 'Pending Model File',
        lastInferenceStatus: 'Not Run',
        lastInferenceAt: null,
        lastError: null,
        requirements: spec.requirements,
        loadError: null,
      };

      metadataCache.set(spec.id, meta);
      results.push(meta);
      continue;
    }

    const stat = fs.statSync(filePath);
    let runtimeSession: ort.InferenceSession | null = null;

    try {
      runtimeSession = await ort.InferenceSession.create(filePath, {
        executionProviders: ['cpu'],
        graphOptimizationLevel: 'all',
        intraOpNumThreads: cpuThreads,
      });
      if (sidecarError) throw new Error(sidecarError);

      const {
        dims,
        inputName,
        inputLayout,
        outputDimensions,
        h,
        w,
      } = extractDimensions(runtimeSession, spec, sidecar);

      const meta: ModelMetadata = {
        id: spec.id,
        filename: spec.filename,
        title: spec.title,
        purpose: spec.purpose,
        architecture: sidecar.architecture || spec.defaultArchitecture,
        format: 'ONNX',
        location: `models/${spec.filename}`,
        exists: true,
        loaded: true,
        fileStatus: 'Found',
        loadStatus: 'Loaded',
        structuralStatus: 'Verified',
        realInferenceStatus:
          tel.lastInferenceStatus === 'Inference Successful'
            ? 'Succeeded'
            : tel.lastInferenceStatus === 'Inference Failed'
              ? 'Failed'
              : 'Not Tested',
        accuracyStatus: 'Not Independently Evaluated',
        sizeBytes: stat.size,
        parameterCount: typeof sidecar.parameterCount === 'number'
          ? sidecar.parameterCount
          : null,
        inputDimensions: dims,
        inputName,
        inputLayout,
        outputNames: [...runtimeSession.outputNames],
        outputDimensions,
        preprocessingRequirements: spec.defaultPreprocessing,
        classMapping: (sidecar.classes || []).map((name, id) => ({ id, name })),
        expectedClasses: sidecar.classes || [],
        supportedClasses: sidecar.classes || [],
        trainingStatus: 'Trained & Exported',
        validationStatus: 'Structurally Verified',
        integrationStatus: 'Loaded; structure verified, accuracy not evaluated',
        lastInferenceStatus: tel.lastInferenceStatus,
        lastInferenceAt: tel.lastInferenceAt,
        lastError: tel.lastError,
        requirements: spec.requirements,
        loadError: null,
      };

      sessionCache.set(spec.id, {
        session: runtimeSession,
        meta,
        sidecar,
        inputHeight: h,
        inputWidth: w,
        inputLayout,
      });

      metadataCache.set(spec.id, meta);
      results.push(meta);
    } catch (err) {
      const message = err instanceof Error
        ? err.message
        : 'Failed to load ONNX session';
      if (runtimeSession) {
        await runtimeSession.release();
      }

      const meta: ModelMetadata = {
        id: spec.id,
        filename: spec.filename,
        title: spec.title,
        purpose: spec.purpose,
        architecture: sidecar.architecture || spec.defaultArchitecture,
        format: 'ONNX',
        location: `models/${spec.filename}`,
        exists: true,
        loaded: false,
        fileStatus: 'Found',
        loadStatus: runtimeSession ? 'Loaded' : 'Failed',
        structuralStatus: runtimeSession ? 'Failed' : 'Not Checked',
        realInferenceStatus:
          tel.lastInferenceStatus === 'Inference Successful'
            ? 'Succeeded'
            : tel.lastInferenceStatus === 'Inference Failed'
              ? 'Failed'
              : 'Not Tested',
        accuracyStatus: 'Not Independently Evaluated',
        sizeBytes: stat.size,
        parameterCount: typeof sidecar.parameterCount === 'number'
          ? sidecar.parameterCount
          : null,
        inputDimensions: null,
        inputName: null,
        inputLayout: 'Unknown',
        outputNames: [],
        outputDimensions: {},
        preprocessingRequirements: spec.defaultPreprocessing,
        classMapping: (sidecar.classes || []).map((name, id) => ({ id, name })),
        expectedClasses: sidecar.classes || [],
        supportedClasses: sidecar.classes || [],
        trainingStatus: 'Trained & Exported',
        validationStatus: 'Validation Failed',
        integrationStatus: runtimeSession
          ? 'Structure validation failed'
          : 'Load Error',
        lastInferenceStatus: tel.lastInferenceStatus,
        lastInferenceAt: tel.lastInferenceAt,
        lastError: tel.lastError,
        requirements: spec.requirements,
        loadError: message,
      };

      metadataCache.set(spec.id, meta);
      results.push(meta);
    }
  }

  initialized = true;
  return results;
}

export async function releaseLoadedModelSessions(): Promise<void> {
  const releaseErrors: string[] = [];
  for (const entry of sessionCache.values()) {
    try {
      await entry.session.release();
    } catch (err) {
      releaseErrors.push(
        err instanceof Error ? err.message : 'Unknown model session release error.'
      );
    }
  }
  sessionCache.clear();
  metadataCache.clear();
  initialized = false;
  if (releaseErrors.length > 0) {
    throw new Error(`Could not release active model sessions: ${releaseErrors.join('; ')}`);
  }
}

async function loadCandidateEntry(
  modelId: ModelSlotId,
  modelPath: string,
  metadataPath: string
): Promise<CachedSessionEntry> {
  const spec = MODEL_SPECS.find((item) => item.id === modelId);
  if (!spec) throw new Error(`Unknown model slot "${modelId}".`);
  const parsed: unknown = JSON.parse(fs.readFileSync(metadataPath, 'utf-8'));
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Candidate metadata must contain a JSON object.');
  }
  const sidecar = parsed as ModelSidecarMeta;
  validateCandidateClassOrder(spec, sidecar);
  const session = await ort.InferenceSession.create(modelPath, {
    executionProviders: ['cpu'],
    graphOptimizationLevel: 'all',
  });

  try {
    const {
      dims,
      inputName,
      inputLayout,
      outputDimensions,
      h,
      w,
    } = extractDimensions(session, spec, sidecar);
    const stat = fs.statSync(modelPath);
    const classes = sidecar.classes || [];
    const meta: ModelMetadata = {
      id: spec.id,
      filename: spec.filename,
      title: spec.title,
      purpose: spec.purpose,
      architecture: sidecar.architecture || spec.defaultArchitecture,
      format: 'ONNX',
      location: 'Versioned candidate',
      exists: true,
      loaded: true,
      fileStatus: 'Found',
      loadStatus: 'Loaded',
      structuralStatus: 'Verified',
      realInferenceStatus: 'Not Tested',
      accuracyStatus: 'Not Independently Evaluated',
      sizeBytes: stat.size,
      parameterCount: typeof sidecar.parameterCount === 'number'
        ? sidecar.parameterCount
        : null,
      inputDimensions: dims,
      inputName,
      inputLayout,
      outputNames: [...session.outputNames],
      outputDimensions,
      preprocessingRequirements: spec.defaultPreprocessing,
      classMapping: classes.map((name, id) => ({ id, name })),
      expectedClasses: classes,
      supportedClasses: classes,
      trainingStatus: 'Trained & Exported',
      validationStatus: 'Structurally Verified',
      integrationStatus: 'Candidate; not active',
      lastInferenceStatus: 'Not Run',
      lastInferenceAt: null,
      lastError: null,
      requirements: spec.requirements,
      loadError: null,
    };
    return {
      session,
      meta,
      sidecar,
      inputHeight: h,
      inputWidth: w,
      inputLayout,
    };
  } catch (err) {
    await session.release();
    throw err;
  }
}

export async function validateModelCandidateFiles(
  modelId: ModelSlotId,
  modelPath: string,
  metadataPath: string
): Promise<{
  inputDimensions: (number | string)[];
  inputLayout: string;
  outputDimensions: Record<string, (number | string)[]>;
  classMapping: Array<{ id: number; name: string }>;
  preprocessingRequirements: string;
}> {
  const entry = await loadCandidateEntry(modelId, modelPath, metadataPath);
  try {
    return {
      inputDimensions: entry.meta.inputDimensions || [],
      inputLayout: entry.inputLayout,
      outputDimensions: entry.meta.outputDimensions,
      classMapping: entry.meta.classMapping,
      preprocessingRequirements: entry.meta.preprocessingRequirements,
    };
  } finally {
    await entry.session.release();
  }
}

// TEMPORARY DIRECT LOCALIZER UPLOADER — safe to remove after Phase 2 verification
export async function validateDirectLocalizerFiles(
  modelPath: string,
  metadataPath: string
): Promise<{
  architecture: string;
  parameterCount: number | null;
  inputName: string | null;
  inputDimensions: (number | string)[];
  inputLayout: string;
  outputNames: string[];
  outputDimensions: Record<string, (number | string)[]>;
  classMapping: Array<{ id: number; name: string }>;
  preprocessingRequirements: string;
}> {
  const spec = MODEL_SPECS.find((item) => item.id === 'defect_localizer');
  if (!spec) {
    throw new Error('Localizer model slot specification not found.');
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(fs.readFileSync(metadataPath, 'utf-8'));
  } catch {
    throw new Error('Metadata file is not valid JSON.');
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Metadata file must contain a JSON object.');
  }
  const sidecar = parsed as ModelSidecarMeta;

  const expectedClasses = ['broken_end', 'hole', 'oil_spot'];
  if (
    !Array.isArray(sidecar.classes) ||
    sidecar.classes.length !== expectedClasses.length ||
    sidecar.classes.some((name, idx) => name !== expectedClasses[idx])
  ) {
    throw new Error(
      `Invalid class order in metadata. Expected [${expectedClasses.join(', ')}], got [${Array.isArray(sidecar.classes) ? sidecar.classes.join(', ') : 'none'}].`
    );
  }

  if (
    !Array.isArray(sidecar.inputSize) ||
    sidecar.inputSize[0] !== 320 ||
    sidecar.inputSize[1] !== 320
  ) {
    throw new Error(
      `Localizer metadata inputSize must be [320, 320]; received [${Array.isArray(sidecar.inputSize) ? sidecar.inputSize.join(', ') : 'missing'}].`
    );
  }

  const session = await ort.InferenceSession.create(modelPath, {
    executionProviders: ['cpu'],
    graphOptimizationLevel: 'all',
  });

  try {
    const {
      dims,
      inputName,
      inputLayout,
      outputDimensions,
      h,
      w,
    } = extractDimensions(session, spec, sidecar);

    if (inputLayout !== 'NCHW' || h !== 320 || w !== 320) {
      throw new Error(
        `Localizer ONNX input must be [batch, 3, 320, 320] NCHW; got [${dims.join(', ')}] (${inputLayout}).`
      );
    }

    const outName = session.outputNames[0];
    const outDims = outputDimensions[outName];
    if (
      !Array.isArray(outDims) ||
      outDims.length !== 3 ||
      outDims[1] !== 7 ||
      outDims[2] !== 2100
    ) {
      throw new Error(
        `Localizer ONNX output shape must be [batch, 7, 2100]; got ${outName}: [${(outDims || []).join(', ')}].`
      );
    }

    return {
      architecture: sidecar.architecture || spec.defaultArchitecture,
      parameterCount:
        typeof sidecar.parameterCount === 'number'
          ? sidecar.parameterCount
          : null,
      inputName,
      inputDimensions: dims,
      inputLayout,
      outputNames: [...session.outputNames],
      outputDimensions,
      classMapping: expectedClasses.map((name, id) => ({ id, name })),
      preprocessingRequirements: spec.defaultPreprocessing,
    };
  } finally {
    await session.release();
  }
}

export async function verifyModelCandidateInference(
  modelId: ModelSlotId,
  modelPath: string,
  metadataPath: string,
  imageBuffer: Buffer
): Promise<{
  inputShape: number[];
  outputShapes: Record<string, number[]>;
  inputLayout: string;
  latencyMs: number;
  predictionSummary: string;
}> {
  const entry = await loadCandidateEntry(modelId, modelPath, metadataPath);
  try {
    const result = await runSampleInference(entry, modelId, imageBuffer);
    return {
      inputShape: [...result.inputTensor.dims],
      outputShapes: result.outputShapes,
      inputLayout: entry.inputLayout,
      latencyMs: result.latencyMs,
      predictionSummary: result.predictionSummary,
    };
  } finally {
    await entry.session.release();
  }
}

export function listUnregisteredModels(): string[] {
  if (!fs.existsSync(MODELS_DIR)) return [];

  const expected = new Set(MODEL_SPECS.map((s) => s.filename));

  return fs.readdirSync(MODELS_DIR).filter(
    (name) =>
      name.toLowerCase().endsWith('.onnx') && !expected.has(name)
  );
}

function softmax(logits: Float32Array | number[]): number[] {
  const arr = Array.from(logits);
  if (arr.length === 0) return [];

  const sumRaw = arr.reduce((a, b) => a + b, 0);
  const allProb = arr.every((v) => v >= 0 && v <= 1);

  if (allProb && Math.abs(sumRaw - 1) < 0.02) return arr;

  const maxVal = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - maxVal));
  const sumExp = exps.reduce((a, b) => a + b, 0) || 1;

  return exps.map((e) => e / sumExp);
}

function describeLocation(
  x: number,
  y: number,
  width: number,
  height: number
): string {
  const cx = x + width / 2;
  const cy = y + height / 2;
  const row = cy < 0.33 ? 'Top' : cy > 0.67 ? 'Bottom' : 'Middle';
  const col = cx < 0.33 ? 'Left' : cx > 0.67 ? 'Right' : 'Center';

  if (row === 'Middle' && col === 'Center') return 'Center';
  return `${row}-${col}`;
}

function calculateIoU(
  a: Pick<DefectBox, 'x' | 'y' | 'width' | 'height'>,
  b: Pick<DefectBox, 'x' | 'y' | 'width' | 'height'>
): number {
  const left = Math.max(a.x, b.x);
  const top = Math.max(a.y, b.y);
  const right = Math.min(a.x + a.width, b.x + b.width);
  const bottom = Math.min(a.y + a.height, b.y + b.height);

  const intersection = Math.max(0, right - left) *
    Math.max(0, bottom - top);

  const areaA = Math.max(0, a.width) * Math.max(0, a.height);
  const areaB = Math.max(0, b.width) * Math.max(0, b.height);
  const union = areaA + areaB - intersection;

  return union > 0 ? intersection / union : 0;
}

/**
 * Class-aware NMS for raw YOLO predictions.
 * Boxes from different classes are not suppressed against each other.
 */
function applyClassAwareNms(
  boxes: Omit<DefectBox, 'regionNumber' | 'locationDescription'>[],
  iouThreshold = 0.45,
  maxDetections = 12
): Omit<DefectBox, 'regionNumber' | 'locationDescription'>[] {
  const sorted = [...boxes].sort(
    (a, b) => b.confidence - a.confidence
  );

  const selected: typeof sorted = [];

  for (const candidate of sorted) {
    const overlapsSelected = selected.some(
      (chosen) =>
        chosen.label === candidate.label &&
        calculateIoU(chosen, candidate) > iouThreshold
    );

    if (!overlapsSelected) {
      selected.push(candidate);
    }

    if (selected.length >= maxDetections) break;
  }

  return selected;
}

function finalizeBoxes(
  boxes: Omit<DefectBox, 'regionNumber' | 'locationDescription'>[]
): DefectBox[] {
  return boxes
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, 12)
    .map((b, idx) => ({
      ...b,
      regionNumber: idx + 1,
      locationDescription: describeLocation(
        b.x,
        b.y,
        b.width,
        b.height
      ),
    }));
}

export function parseLocalizationBoxes(
  outputData: Float32Array,
  dims: readonly number[],
  inputWidth: number,
  inputHeight: number,
  classes: string[],
  confThreshold: number,
  classConfidenceThresholds: Record<string, number> = {}
): DefectBox[] {
  const rawBoxes: Omit<
    DefectBox,
    'regionNumber' | 'locationDescription'
  >[] = [];

  if (dims.length !== 3) return [];

  // End-to-end/NMS output: [1, N, 6].
  // x1, y1, x2, y2, score, class ID.
  if (dims[2] === 6) {
    const n = dims[1];

    for (let i = 0; i < n; i++) {
      const off = i * 6;
      const score = outputData[off + 4];

      if (!Number.isFinite(score)) continue;

      const classId = outputData[off + 5];
      if (
        !Number.isFinite(classId) ||
        !Number.isInteger(classId) ||
        classId < 0 ||
        classId >= classes.length
      ) {
        throw new Error(`Localizer returned an out-of-range class ID: ${classId}.`);
      }
      const className = classes[classId];
      if (!className) {
        throw new Error(`Localizer returned an out-of-range class ID: ${classId}.`);
      }
      const classThreshold =
        classConfidenceThresholds[className] ?? confThreshold;
      if (
        !Number.isFinite(classThreshold) ||
        classThreshold < 0 ||
        classThreshold > 1
      ) {
        throw new Error(`Invalid confidence threshold for class "${className}".`);
      }
      if (score < classThreshold) continue;

      const rawX1 = outputData[off];
      const rawY1 = outputData[off + 1];
      const rawX2 = outputData[off + 2];
      const rawY2 = outputData[off + 3];

      const normalized =
        rawX2 <= 1.05 &&
        rawY2 <= 1.05 &&
        rawX1 >= 0 &&
        rawY1 >= 0;

      const x1 = Math.max(
        0,
        Math.min(1, normalized ? rawX1 : rawX1 / inputWidth)
      );
      const y1 = Math.max(
        0,
        Math.min(1, normalized ? rawY1 : rawY1 / inputHeight)
      );
      const x2 = Math.max(
        0,
        Math.min(1, normalized ? rawX2 : rawX2 / inputWidth)
      );
      const y2 = Math.max(
        0,
        Math.min(1, normalized ? rawY2 : rawY2 / inputHeight)
      );

      const clsIdx = classId;
      if (x2 <= x1 || y2 <= y1) continue;

      rawBoxes.push({
        label: classes[clsIdx],
        confidence: Number(score.toFixed(4)),
        sourceType: 'bbox',
        x: Number(x1.toFixed(6)),
        y: Number(y1.toFixed(6)),
        width: Number((x2 - x1).toFixed(6)),
        height: Number((y2 - y1).toFixed(6)),
      });
    }

    return finalizeBoxes(rawBoxes);
  }

  const channelsFirst = dims[1] >= 5 && dims[2] > dims[1];
  const channelsLast = dims[2] >= 5 && dims[1] > dims[2];

  if (!channelsFirst && !channelsLast) return [];

  const numClasses = channelsFirst ? dims[1] - 4 : dims[2] - 4;
  const numAnchors = channelsFirst ? dims[2] : dims[1];

  const thresholdsByClass: number[] = [];
  for (let c = 0; c < numClasses; c++) {
    const clsName = classes[c];
    if (!clsName) {
      throw new Error(`Localizer returned an out-of-range class ID: ${c}.`);
    }
    const classThreshold = classConfidenceThresholds[clsName] ?? confThreshold;
    if (
      !Number.isFinite(classThreshold) ||
      classThreshold < 0 ||
      classThreshold > 1
    ) {
      throw new Error(
        `Invalid confidence threshold for class "${clsName}".`
      );
    }
    thresholdsByClass.push(classThreshold);
  }

  let maxCoordAbs = 0;
  for (let i = 0; i < numAnchors; i++) {
    const coords = channelsFirst
      ? [
          outputData[i],
          outputData[numAnchors + i],
          outputData[2 * numAnchors + i],
          outputData[3 * numAnchors + i],
        ]
      : [
          outputData[i * dims[2]],
          outputData[i * dims[2] + 1],
          outputData[i * dims[2] + 2],
          outputData[i * dims[2] + 3],
        ];
    for (const v of coords) {
      if (Number.isFinite(v)) {
        maxCoordAbs = Math.max(maxCoordAbs, Math.abs(v));
      }
    }
  }
  const normalizedCoords = maxCoordAbs > 0 && maxCoordAbs <= 1.05;

  for (let i = 0; i < numAnchors; i++) {
    let bestCls = -1;
    let bestScore = -1;

    for (let c = 0; c < numClasses; c++) {
      const index = channelsFirst
        ? (4 + c) * numAnchors + i
        : i * dims[2] + 4 + c;

      const score = outputData[index];
      if (!Number.isFinite(score)) {
        continue;
      }

      // Only compete among classes that satisfy their own confidence threshold so
      // a sub-threshold score on another class (e.g. oil_spot 0.33 < 0.35) cannot
      // mask a qualifying lower-threshold detection (e.g. hole 0.31 >= 0.20).
      if (score >= thresholdsByClass[c] && score > bestScore) {
        bestScore = score;
        bestCls = c;
      }
    }

    if (bestCls < 0) continue;

    const cx = channelsFirst
      ? outputData[i]
      : outputData[i * dims[2]];

    const cy = channelsFirst
      ? outputData[numAnchors + i]
      : outputData[i * dims[2] + 1];

    const bw = channelsFirst
      ? outputData[2 * numAnchors + i]
      : outputData[i * dims[2] + 2];

    const bh = channelsFirst
      ? outputData[3 * numAnchors + i]
      : outputData[i * dims[2] + 3];

    if (![cx, cy, bw, bh].every((v) => Number.isFinite(v))) continue;

    const x1Raw = cx - bw / 2;
    const y1Raw = cy - bh / 2;
    const x2Raw = cx + bw / 2;
    const y2Raw = cy + bh / 2;

    const x1 = Math.max(0, Math.min(1, normalizedCoords ? x1Raw : x1Raw / inputWidth));
    const y1 = Math.max(0, Math.min(1, normalizedCoords ? y1Raw : y1Raw / inputHeight));
    const x2 = Math.max(0, Math.min(1, normalizedCoords ? x2Raw : x2Raw / inputWidth));
    const y2 = Math.max(0, Math.min(1, normalizedCoords ? y2Raw : y2Raw / inputHeight));

    if (x2 <= x1 || y2 <= y1) continue;

    rawBoxes.push({
      label: classes[bestCls],
      confidence: Number(bestScore.toFixed(4)),
      sourceType: 'bbox',
      x: Number(x1.toFixed(6)),
      y: Number(y1.toFixed(6)),
      width: Number((x2 - x1).toFixed(6)),
      height: Number((y2 - y1).toFixed(6)),
    });
  }

  return finalizeBoxes(
    applyClassAwareNms(rawBoxes, 0.45, 12)
  );
}

/**
 * Convert normalized boxes from letterboxed model-input coordinates
 * into normalized coordinates of the original oriented image.
 */
export function mapYoloBoxesToOriginalImage(
  boxes: DefectBox[],
  prep: YoloImageGeometry,
  inputWidth: number,
  inputHeight: number
): DefectBox[] {
  if (boxes.length === 0) return [];

  const mapped: Omit<
    DefectBox,
    'regionNumber' | 'locationDescription'
  >[] = [];

  for (const box of boxes) {
    const modelX1 = box.x * inputWidth;
    const modelY1 = box.y * inputHeight;
    const modelX2 = (box.x + box.width) * inputWidth;
    const modelY2 = (box.y + box.height) * inputHeight;

    const originalX1 = (modelX1 - prep.padX) / prep.scale;
    const originalY1 = (modelY1 - prep.padY) / prep.scale;
    const originalX2 = (modelX2 - prep.padX) / prep.scale;
    const originalY2 = (modelY2 - prep.padY) / prep.scale;

    const x1 = Math.max(0, Math.min(prep.originalWidth, originalX1));
    const y1 = Math.max(0, Math.min(prep.originalHeight, originalY1));
    const x2 = Math.max(0, Math.min(prep.originalWidth, originalX2));
    const y2 = Math.max(0, Math.min(prep.originalHeight, originalY2));

    if (x2 <= x1 || y2 <= y1) continue;

    const x = x1 / prep.originalWidth;
    const y = y1 / prep.originalHeight;
    const width = (x2 - x1) / prep.originalWidth;
    const height = (y2 - y1) / prep.originalHeight;

    mapped.push({
      label: box.label,
      confidence: box.confidence,
      sourceType: box.sourceType,
      x: Number(x.toFixed(6)),
      y: Number(y.toFixed(6)),
      width: Number(width.toFixed(6)),
      height: Number(height.toFixed(6)),
    });
  }

  return finalizeBoxes(mapped);
}

async function parseSegmentationOutput(
  outputData: Float32Array,
  dims: readonly number[],
  classes: string[],
  confThreshold: number
): Promise<{
  boxes: DefectBox[];
  maskPngBuffer: Buffer | null;
}> {
  if (dims.length !== 4 || dims[2] < 16 || dims[3] < 16) {
    return { boxes: [], maskPngBuffer: null };
  }

  const channels = dims[1];
  const maskH = dims[2];
  const maskW = dims[3];
  const plane = maskH * maskW;
  const classMap = new Int16Array(plane).fill(-1);
  const confMap = new Float32Array(plane);
  const rgba = Buffer.alloc(plane * 4);

  const sigmoid = (v: number) =>
    1 / (1 + Math.exp(-Math.max(-30, Math.min(30, v))));

  for (let p = 0; p < plane; p++) {
    if (channels === 1) {
      const raw = outputData[p];
      const prob = raw >= 0 && raw <= 1 ? raw : sigmoid(raw);

      if (prob >= confThreshold) {
        classMap[p] = 0;
        confMap[p] = prob;
        rgba[p * 4] = 220;
        rgba[p * 4 + 1] = 38;
        rgba[p * 4 + 2] = 38;
        rgba[p * 4 + 3] = 105;
      }
    } else {
      const logits: number[] = [];

      for (let c = 0; c < channels; c++) {
        logits.push(outputData[c * plane + p]);
      }

      const probs = softmax(logits);
      let bestC = 0;
      let bestP = probs[0] || 0;

      for (let c = 1; c < channels; c++) {
        if (probs[c] > bestP) {
          bestP = probs[c];
          bestC = c;
        }
      }

      const clsName = (classes[bestC] || '').toLowerCase();
      const isBg =
        bestC === 0 &&
        (clsName === '' || clsName === 'background' || clsName === 'normal');

      if (!isBg && bestP >= confThreshold) {
        classMap[p] = bestC;
        confMap[p] = bestP;
        rgba[p * 4] = 220;
        rgba[p * 4 + 1] = 38;
        rgba[p * 4 + 2] = 38;
        rgba[p * 4 + 3] = 105;
      }
    }
  }

  const visited = new Uint8Array(plane);
  const minArea = Math.max(4, Math.floor(plane * 0.004));

  const rawBoxes: Omit<
    DefectBox,
    'regionNumber' | 'locationDescription'
  >[] = [];

  for (let start = 0; start < plane; start++) {
    if (visited[start] || classMap[start] < 0) continue;

    const targetClass = classMap[start];
    const stack = [start];
    visited[start] = 1;

    let minX = maskW;
    let minY = maskH;
    let maxX = 0;
    let maxY = 0;
    let area = 0;
    let confSum = 0;

    while (stack.length > 0) {
      const idx = stack.pop()!;
      const y = Math.floor(idx / maskW);
      const x = idx % maskW;

      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);

      area++;
      confSum += confMap[idx];

      const neighbors = [
        x > 0 ? idx - 1 : -1,
        x + 1 < maskW ? idx + 1 : -1,
        y > 0 ? idx - maskW : -1,
        y + 1 < maskH ? idx + maskW : -1,
      ];

      for (const n of neighbors) {
        if (n >= 0 && !visited[n] && classMap[n] === targetClass) {
          visited[n] = 1;
          stack.push(n);
        }
      }
    }

    if (area < minArea) continue;

    const bx = minX / maskW;
    const by = minY / maskH;
    const bw = Math.max(0.015, (maxX - minX + 1) / maskW);
    const bh = Math.max(0.015, (maxY - minY + 1) / maskH);

    rawBoxes.push({
      label:
        classes[targetClass] ||
        (channels === 1 ? classes[0] || 'Defect' : `Defect #${targetClass}`),
      confidence: Number((confSum / area).toFixed(4)),
      sourceType: 'segmentation',
      x: Number(bx.toFixed(4)),
      y: Number(by.toFixed(4)),
      width: Number(Math.min(1 - bx, bw).toFixed(4)),
      height: Number(Math.min(1 - by, bh).toFixed(4)),
    });
  }

  if (rawBoxes.length === 0) {
    return { boxes: [], maskPngBuffer: null };
  }

  const maskPngBuffer = await sharp(rgba, {
    raw: { width: maskW, height: maskH, channels: 4 },
  }).png().toBuffer();

  return {
    boxes: finalizeBoxes(rawBoxes),
    maskPngBuffer,
  };
}

function formatAnnotatedBoxLabel(label: string): string {
  const normalized = label.trim().toLowerCase().replace(/[\s-]+/g, '_');
  if (normalized === 'oil_spot') return 'Oil Spot';
  if (normalized === 'hole') return 'Hole';
  if (normalized === 'broken_end') return 'Broken Thread';
  return label;
}

async function renderAnnotatedImage(
  originalBuffer: Buffer,
  boxes: DefectBox[],
  outputFilename: string,
  maskPngBuffer: Buffer | null = null
): Promise<string | null> {
  if (boxes.length === 0) return null;

  const orientedBuffer = await sharp(originalBuffer).rotate().toBuffer();
  const meta = await sharp(orientedBuffer).metadata();
  const w = meta.width || 640;
  const h = meta.height || 480;

  const rectsSvg = boxes.map((box) => {
    const bx = Math.max(0, Math.min(Math.max(0, w - 2), Math.round(box.x * w)));
    const by = Math.max(0, Math.min(Math.max(0, h - 2), Math.round(box.y * h)));
    const bw = Math.max(2, Math.min(w - bx, Math.round(box.width * w)));
    const bh = Math.max(2, Math.min(h - by, Math.round(box.height * h)));

    const displayName = formatAnnotatedBoxLabel(box.label);
    const labelText =
      `#${box.regionNumber} ${displayName} (${(
        box.confidence * 100
      ).toFixed(1)}%)`
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;');

    const labelY = Math.max(22, by - 4);
    const tagWidth = Math.min(w, Math.max(40, labelText.length * 8 + 14));
    const tagX = Math.max(0, Math.min(bx, w - tagWidth));

    return `
      <rect x="${bx}" y="${by}" width="${bw}" height="${bh}" fill="none" stroke="#DC2626" stroke-width="3" />
      <rect x="${tagX}" y="${labelY - 20}" width="${tagWidth}" height="22" fill="#DC2626" rx="3" />
      <text x="${tagX + 6}" y="${labelY - 5}" fill="#FFFFFF" font-family="sans-serif" font-size="13" font-weight="bold">${labelText}</text>
    `;
  }).join('\n');

  const svgOverlay = Buffer.from(
    `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">${rectsSvg}</svg>`
  );

  const composites: OverlayOptions[] = [];

  if (maskPngBuffer) {
    const resizedMask = await sharp(maskPngBuffer)
      .resize(w, h, { fit: 'fill', kernel: sharp.kernel.nearest })
      .png()
      .toBuffer();

    composites.push({ input: resizedMask, top: 0, left: 0 });
  }

  composites.push({ input: svgOverlay, top: 0, left: 0 });

  const outPath = resolveSafePath(UPLOADS_DIR, outputFilename);

  await sharp(orientedBuffer)
    .composite(composites)
    .png()
    .toFile(outPath);

  return `/api/uploads/${outputFilename}?v=${Date.now()}`;
}

function removeUploadArtifactIfPresent(filename: string): void {
  try {
    const filePath = resolveSafePath(UPLOADS_DIR, filename);
    if (fs.existsSync(filePath)) {
      fs.unlinkSync(filePath);
    }
  } catch {
    // ignore cleanup errors
  }
}

export interface FullInferenceResult {
  status: SectionStatus;
  defectCategory: string | null;
  confidence: number | null;
  classProbabilities: ClassProbability[];
  defectBoxes: DefectBox[];
  localizationMode: 'bounding_box' | 'segmentation' | 'none' | 'pending';
  annotatedImageUrl: string | null;
  materialPrediction: string | null;
  materialConfidence: number | null;
  materialStatus: MaterialStatus;
  materialProbabilities: ClassProbability[];
  stageTrace: InspectionStageEvent[];
  timings: ProcessingTimings;
  enhancedImageUrl: string | null;
  enhancementApplied: boolean;
  enhancementMethod: string | null;
  enhancementNote: string | null;
  modelSnapshot: {
    classifier: string;
    localizer: string;
    material: string;
  };
  errorMessage: string | null;
}

export function deriveInspectionStatus(
  localizerAvailable: boolean,
  localizationSucceeded: boolean,
  detectionCount: number
): SectionStatus {
  if (!localizerAvailable) return 'Unsupported';
  if (!localizationSucceeded) return 'Inspection Inconclusive';
  return detectionCount > 0
    ? 'AI Candidate Detections (Not Verified)'
    : 'No Defect Detected (Not Certified)';
}

export async function runSectionInference(
  imageBuffer: Buffer,
  sectionId: string,
  settings: CalibrationSettings,
  options: {
    applyEnhancement?: boolean;
    onStage?: (event: InspectionStageEvent) => void;
    stopOnQualityGate?: boolean;
    allowSevereQualityOverride?: boolean;
  } = {}
): Promise<{
  analysis: Awaited<ReturnType<typeof analyzeAndPreprocessImage>>;
  inference: FullInferenceResult | null;
  qualityGateTriggered: boolean;
  stageTrace: InspectionStageEvent[];
}> {
  await initializeModels(false);

  const totalStart = process.hrtime.bigint();
  const stageTrace: InspectionStageEvent[] = [];

  const emitStage = (
    stage: InspectionStageId,
    label: string,
    state: InspectionStageState,
    detail: string,
    elapsedMs?: number
  ) => {
    const evt: InspectionStageEvent = {
      stage,
      label,
      state,
      detail,
      elapsedMs,
    };

    const existingIdx = stageTrace.findIndex((s) => s.stage === stage);

    if (existingIdx >= 0) stageTrace[existingIdx] = evt;
    else stageTrace.push(evt);

    options.onStage?.(evt);
  };

  emitStage(
    'received',
    'Image received',
    'completed',
    'Validated image format and resolution headers.'
  );

  const classifierEntry = sessionCache.get('defect_classifier_cond');
  const targetSize = classifierEntry ? classifierEntry.inputWidth : 224;

  emitStage(
    'quality_assessment',
    'Image quality assessment',
    'active',
    'Measuring brightness, sharpness, sensor noise, and spatial lighting uniformity.'
  );

  const qaStart = process.hrtime.bigint();
  const originalAnalysis = await analyzeAndPreprocessImage(
    imageBuffer,
    settings,
    targetSize
  );

  const qaMs = Number(
    (Number(process.hrtime.bigint() - qaStart) / 1e6).toFixed(1)
  );

  const isSevereQualityFailure =
    originalAnalysis.qualityMetrics.qualitySeverity === 'severe_failure';
  const shouldStopForQuality =
    originalAnalysis.qualityMetrics.issues.length > 0 &&
    (options.stopOnQualityGate ||
      (isSevereQualityFailure && !options.allowSevereQualityOverride));
  if (
    shouldStopForQuality
  ) {
    const isSevere = isSevereQualityFailure;

    emitStage(
      'quality_assessment',
      'Image quality assessment',
      'warning',
      isSevere
        ? 'Severe image quality issue detected; recapture recommended.'
        : 'Minor quality warning detected; awaiting user confirmation.',
      qaMs
    );

    return {
      analysis: originalAnalysis,
      inference: null,
      qualityGateTriggered: true,
      stageTrace,
    };
  }

  emitStage(
    'quality_assessment',
    'Image quality assessment',
    originalAnalysis.qualityMetrics.issues.length > 0
      ? 'warning'
      : 'completed',
    `Condition: ${originalAnalysis.qualityMetrics.imageCondition} · Uniformity ${(
      originalAnalysis.qualityMetrics.lightingUniformity * 100
    ).toFixed(0)}%`,
    qaMs
  );

  emitStage(
    'preprocessing',
    'Image preprocessing',
    'active',
    options.applyEnhancement
      ? 'Preparing original-image model inputs; optional illumination correction is comparison-only.'
      : 'Preparing model inputs from the original uploaded image.'
  );

  const inferencePrep = originalAnalysis;
  const inferenceBuffer = imageBuffer;
  let enhancedImageUrl: string | null = null;
  let enhancementApplied = false;
  let enhancementMethod: string | null = null;
  let enhancementNote: string | null = null;

  const enhFilename = `${sectionId}_enhanced.png`;
  if (options.applyEnhancement) {
    if (
      originalAnalysis.qualityMetrics.enhancementRecommendation.appropriate
    ) {
      const enhancedBuf = await applySafeIlluminationCorrection(imageBuffer);
      const enhPath = resolveSafePath(UPLOADS_DIR, enhFilename);

      fs.writeFileSync(enhPath, enhancedBuf);
      enhancedImageUrl = `/api/uploads/${enhFilename}?v=${Date.now()}`;
      enhancementApplied = true;

      enhancementMethod =
        originalAnalysis.qualityMetrics.enhancementRecommendation.method;

      enhancementNote =
        'Illumination-corrected comparison saved separately; all model inference used the original upload.';
    } else {
      removeUploadArtifactIfPresent(enhFilename);
      enhancementNote =
        originalAnalysis.qualityMetrics.enhancementRecommendation.reason;
    }
  } else {
    removeUploadArtifactIfPresent(enhFilename);
  }

  emitStage(
    'preprocessing',
    'Image preprocessing',
    'completed',
    enhancementApplied
      ? 'Optional corrected comparison created; model inputs remain the original image.'
      : 'Model tensors prepared from the original upload.',
    inferencePrep.preprocessingMs
  );

  let status: SectionStatus = 'Inspection Inconclusive';
  let defectCategory: string | null = null;
  let confidence: number | null = null;
  let classProbabilities: ClassProbability[] = [];
  let defectBoxes: DefectBox[] = [];
  let localizationMode:
    | 'bounding_box'
    | 'segmentation'
    | 'none'
    | 'pending' = 'pending';
  let annotatedImageUrl: string | null = null;
  let materialPrediction: string | null = null;
  let materialConfidence: number | null = null;
  let materialStatus: MaterialStatus = 'Unknown / Needs Review';
  let materialProbabilities: ClassProbability[] = [];
  let classificationMs: number | null = null;
  let localizationMs: number | null = null;
  let materialMs: number | null = null;
  let errorMessage: string | null = null;

  const classifierMeta = metadataCache.get('defect_classifier_cond');
  const localizerMeta = metadataCache.get('defect_localizer');
  const materialMeta = metadataCache.get('material_classifier');

  const modelSnapshot = {
    classifier: classifierEntry
      ? `${classifierMeta?.filename} (${classifierMeta?.architecture})`
      : classifierMeta?.loadError
        ? `Load Failed: ${classifierMeta.loadError}`
        : 'Pending (defect_classifier_cond.onnx missing)',
    localizer: sessionCache.has('defect_localizer')
      ? `${localizerMeta?.filename} (${localizerMeta?.architecture})`
      : localizerMeta?.loadError
        ? `Load Failed: ${localizerMeta.loadError}`
        : 'Pending (defect_localizer_finetuned.onnx missing)',
    material: sessionCache.has('material_classifier')
      ? `${materialMeta?.filename} (${materialMeta?.architecture})`
      : materialMeta?.loadError
        ? `Load Failed: ${materialMeta.loadError}`
        : 'Pending (material_classifier.onnx missing)',
  };

  // 1. Material classification.
  const materialEntry = sessionCache.get('material_classifier');

  if (materialEntry) {
    emitStage(
      'material_identification',
      'Material identification',
      'active',
      `Running ${materialEntry.meta.filename} (${materialEntry.meta.architecture})...`
    );

    try {
      const t0 = process.hrtime.bigint();

      // Reuse preprocessing only when BOTH dimensions match.
      const canReusePreprocessing =
        materialEntry.inputWidth === inferencePrep.tensorWidth &&
        materialEntry.inputHeight === inferencePrep.tensorHeight;

      const materialTensorData = canReusePreprocessing
        ? inferencePrep.tensorNCHW
        : await createNormalizedImageTensor(
            inferenceBuffer,
            materialEntry.inputWidth,
            materialEntry.inputHeight
          );

      if (
        materialTensorData.length !==
        3 * materialEntry.inputWidth * materialEntry.inputHeight
      ) {
        throw new Error(
          `Material preprocessing produced an invalid tensor for ${materialEntry.inputWidth}x${materialEntry.inputHeight}.`
        );
      }

      const inputName = materialEntry.session.inputNames[0];
      if (!inputName) throw new Error('Material model has no input tensor name.');

      const tensor = createInputTensor(
        materialTensorData,
        materialEntry.inputHeight,
        materialEntry.inputWidth,
        materialEntry.inputLayout
      );

      const outputMap = await materialEntry.session.run({
        [inputName]: tensor,
      });

      materialMs = Number(
        (Number(process.hrtime.bigint() - t0) / 1e6).toFixed(2)
      );

      const outputName = materialEntry.session.outputNames[0];
      if (!outputName || !outputMap[outputName]) {
        throw new Error('Material model returned no output tensor.');
      }

      const rawOutput = outputMap[outputName].data as Float32Array;
      const classes = materialEntry.sidecar.classes || [];

      if (rawOutput.length === 0) {
        throw new Error('Material model returned an empty output tensor.');
      }

      if (classes.length > 0 && classes.length !== rawOutput.length) {
        throw new Error(
          `Material class mismatch: model returned ${rawOutput.length} outputs, but metadata contains ${classes.length} classes.`
        );
      }

      const matThreshold =
        materialEntry.sidecar.confidenceThreshold ??
        settings.confidenceThreshold;

      const materialResult = evaluateExperimentalMaterial(
        classes,
        rawOutput,
        matThreshold,
        {
          rawLogits: rawOutput,
          temperature: materialEntry.sidecar.temperature,
          minProbabilityMargin: materialEntry.sidecar.minProbabilityMargin,
          maxNormalizedEntropy: materialEntry.sidecar.maxNormalizedEntropy,
          minLogitMargin: materialEntry.sidecar.minLogitMargin,
          maxFreeEnergy: materialEntry.sidecar.maxFreeEnergy,
        }
      );

      materialProbabilities = materialResult.probabilities
        .map((p, idx) => ({
          label: classes[idx] || `Material #${idx}`,
          probability: Number(p.toFixed(4)),
        }))
        .sort((a, b) => b.probability - a.probability);

      materialPrediction = materialResult.prediction;
      materialConfidence = materialResult.confidence;
      materialStatus = materialResult.status;

      recordTelemetry('material_classifier', 'Inference Successful');

      const rejectionDetailMap: Record<MaterialRejectionReason, string> = {
        below_confidence_threshold: 'below confidence threshold',
        insufficient_probability_margin: `narrow margin vs runner-up (${(materialResult.probabilityMargin * 100).toFixed(1)}%)`,
        high_prediction_entropy: `high uncertainty entropy (${materialResult.normalizedEntropy.toFixed(2)})`,
        insufficient_logit_margin: `weak logit separation (${materialResult.logitMargin?.toFixed(2) ?? 'n/a'})`,
        high_ood_energy: 'out-of-distribution energy gate triggered',
        unsupported_category: 'unsupported fabric category',
      };

      emitStage(
        'material_identification',
        'Material identification',
        materialStatus === 'Experimental Prediction' ? 'completed' : 'warning',
        materialPrediction === 'Unknown'
          ? `Unknown / Needs Review. Top visual category: ${materialResult.topCategory} (${(materialResult.confidence * 100).toFixed(1)}%; ${materialResult.rejectionReason ? rejectionDetailMap[materialResult.rejectionReason] : 'uncertain'}).`
          : `${materialPrediction} (${(materialResult.confidence * 100).toFixed(1)}%, margin ${(materialResult.probabilityMargin * 100).toFixed(1)}%) — experimental visual prediction, not verified fiber composition or OOD-validated.`,
        materialMs
      );
    } catch (err) {
      const msg = err instanceof Error
        ? err.message
        : 'Unknown material inference error.';

      materialPrediction = 'Unknown';
      materialConfidence = null;
      materialStatus = 'Analysis Failed';
      recordTelemetry('material_classifier', 'Inference Failed', msg);
      errorMessage = errorMessage || `Material classifier error: ${msg}`;

      emitStage(
        'material_identification',
        'Material identification',
        'failed',
        msg,
        materialMs ?? undefined
      );
    }
  } else if (materialMeta?.exists && materialMeta?.loadError) {
    materialPrediction = 'Unknown';
    materialStatus = 'Analysis Failed';
    emitStage(
      'material_identification',
      'Material identification',
      'failed',
      `Load error: ${materialMeta.loadError}`
    );
  } else {
    materialPrediction = 'Unknown';
    materialStatus = 'Unknown / Needs Review';
    emitStage(
      'material_identification',
      'Material identification',
      'skipped',
      'Unknown: the material classifier is not available.'
    );
  }

  // 2. Defect classification.
  if (classifierEntry) {
    emitStage(
      'defect_detection',
      'Defect detection',
      'active',
      `Running ${classifierEntry.meta.filename} (${classifierEntry.meta.architecture})...`
    );

    try {
      const t0 = process.hrtime.bigint();
      const inputName = classifierEntry.session.inputNames[0];

      if (!inputName) throw new Error('Defect classifier has no input tensor name.');

      // Use existing preprocessing only when both dimensions match.
      // Otherwise generate a tensor for the model's exact input shape.
      const classifierTensorData =
        classifierEntry.inputWidth === inferencePrep.tensorWidth &&
        classifierEntry.inputHeight === inferencePrep.tensorHeight
          ? inferencePrep.tensorNCHW
          : await createNormalizedImageTensor(
              inferenceBuffer,
              classifierEntry.inputWidth,
              classifierEntry.inputHeight
            );

      const tensor = createInputTensor(
        classifierTensorData,
        classifierEntry.inputHeight,
        classifierEntry.inputWidth,
        classifierEntry.inputLayout
      );

      const outputMap = await classifierEntry.session.run({
        [inputName]: tensor,
      });

      classificationMs = Number(
        (Number(process.hrtime.bigint() - t0) / 1e6).toFixed(2)
      );

      const outputName = classifierEntry.session.outputNames[0];
      const firstOutput = outputName ? outputMap[outputName] : undefined;

      if (!firstOutput) {
        throw new Error('Defect classifier returned no output tensor.');
      }

      const probs = softmax(firstOutput.data as Float32Array);
      const classes = classifierEntry.sidecar.classes || [];

      classProbabilities = probs
        .map((p, idx) => ({
          label: classes[idx] || `Class ${idx}`,
          probability: Number(p.toFixed(4)),
        }))
        .sort((a, b) => b.probability - a.probability);

      if (classProbabilities.length > 0) {
        const top = classProbabilities[0];
        confidence = top.probability;
        defectCategory = top.label;

        const threshold =
          classifierEntry.sidecar.confidenceThreshold ??
          settings.confidenceThreshold;

        recordTelemetry('defect_classifier_cond', 'Inference Successful');

        emitStage(
          'defect_detection',
          'Defect detection',
          top.probability < threshold ? 'warning' : 'completed',
          `Classifier output only: ${defectCategory} · ${(top.probability * 100).toFixed(1)}%; not a defect confirmation.`,
          classificationMs
        );
      } else {
        status = 'Analysis Failed';
        errorMessage = 'Classifier returned empty output tensor.';
        recordTelemetry(
          'defect_classifier_cond',
          'Inference Failed',
          errorMessage
        );

        emitStage(
          'defect_detection',
          'Defect detection',
          'failed',
          errorMessage,
          classificationMs
        );
      }
    } catch (err) {
      status = 'Analysis Failed';
      errorMessage = err instanceof Error
        ? err.message
        : 'Classifier inference error.';

      recordTelemetry(
        'defect_classifier_cond',
        'Inference Failed',
        errorMessage
      );

      emitStage(
        'defect_detection',
        'Defect detection',
        'failed',
        errorMessage
      );
    }
  } else if (classifierMeta?.exists && classifierMeta?.loadError) {
    status = 'Analysis Failed';
    errorMessage = `Classifier load error: ${classifierMeta.loadError}`;

    emitStage(
      'defect_detection',
      'Defect detection',
      'failed',
      errorMessage
    );
  } else {
    emitStage(
      'defect_detection',
      'Defect detection',
      'skipped',
      'defect_classifier_cond.onnx not trained/loaded — Model Pending.'
    );
  }

  // 3. Defect localization.
  const localizerEntry = sessionCache.get('defect_localizer');

  if (localizerEntry) {
    emitStage(
      'defect_localization',
      'Defect localization',
      'active',
      `Running ${localizerEntry.meta.filename} (${localizerEntry.meta.architecture})...`
    );

    try {
      const t0 = process.hrtime.bigint();
      const inputName = localizerEntry.session.inputNames[0];

      if (!inputName) throw new Error('Localizer has no input tensor name.');

      const yoloPrep = await createYoloInputFromImage(
        inferenceBuffer,
        localizerEntry.inputWidth,
        localizerEntry.inputHeight,
        localizerEntry.inputLayout
      );

      const outputMap = await localizerEntry.session.run({
        [inputName]: yoloPrep.tensor,
      });

      const outputName = localizerEntry.session.outputNames[0];
      const firstOutput = outputName ? outputMap[outputName] : undefined;

      if (!firstOutput) {
        throw new Error('Localizer returned no output tensor.');
      }

      const classes = localizerEntry.sidecar.classes || [];
      const locConf =
        localizerEntry.sidecar.confidenceThreshold ?? 0.35;

      let maskPngBuffer: Buffer | null = null;

      if (
        firstOutput.dims.length === 4 &&
        firstOutput.dims[2] >= 16 &&
        firstOutput.dims[3] >= 16
      ) {
        const segResult = await parseSegmentationOutput(
          firstOutput.data as Float32Array,
          firstOutput.dims,
          classes,
          locConf
        );

        defectBoxes = segResult.boxes;
        maskPngBuffer = segResult.maskPngBuffer;
        localizationMode =
          defectBoxes.length > 0 ? 'segmentation' : 'none';
      } else {
        const modelSpaceBoxes = parseLocalizationBoxes(
          firstOutput.data as Float32Array,
          firstOutput.dims,
          localizerEntry.inputWidth,
          localizerEntry.inputHeight,
          classes,
          locConf,
          localizerEntry.sidecar.classConfidenceThresholds
        );

        defectBoxes = mapYoloBoxesToOriginalImage(
          modelSpaceBoxes,
          yoloPrep,
          localizerEntry.inputWidth,
          localizerEntry.inputHeight
        );

        localizationMode =
          defectBoxes.length > 0 ? 'bounding_box' : 'none';
      }

      if (defectBoxes.length > 0) {
        annotatedImageUrl = await renderAnnotatedImage(
          imageBuffer,
          defectBoxes,
          `${sectionId}_annotated.png`,
          maskPngBuffer
        );
      } else {
        removeUploadArtifactIfPresent(`${sectionId}_annotated.png`);
      }

      localizationMs = Number(
        (Number(process.hrtime.bigint() - t0) / 1e6).toFixed(2)
      );

      recordTelemetry('defect_localizer', 'Inference Successful');

      emitStage(
        'defect_localization',
        'Defect localization',
        defectBoxes.length > 0 ? 'completed' : 'warning',
        defectBoxes.length > 0
          ? `Marked ${defectBoxes.length} defect region(s) via ${
              localizationMode === 'segmentation'
                ? 'pixel mask + boxes'
                : 'bounding boxes'
            }.`
          : 'No defect region was localized at the configured threshold; classifier output does not establish a location.',
        localizationMs
      );
    } catch (err) {
      const msg = err instanceof Error
        ? err.message
        : 'Unknown localization error.';

      localizationMode = 'none';
      localizationMs = null;
      removeUploadArtifactIfPresent(`${sectionId}_annotated.png`);

      recordTelemetry('defect_localizer', 'Inference Failed', msg);
      errorMessage = errorMessage || `Defect localization error: ${msg}`;

      emitStage(
        'defect_localization',
        'Defect localization',
        'failed',
        msg
      );
    }
  } else if (localizerMeta?.exists && localizerMeta?.loadError) {
    localizationMode = 'none';
    removeUploadArtifactIfPresent(`${sectionId}_annotated.png`);

    emitStage(
      'defect_localization',
      'Defect localization',
      'failed',
      `Load error: ${localizerMeta.loadError}`
    );
  } else {
    localizationMode = 'none';
    removeUploadArtifactIfPresent(`${sectionId}_annotated.png`);

    emitStage(
      'defect_localization',
      'Defect localization',
      'skipped',
      'defect_localizer_finetuned.onnx not trained/loaded — Localization Pending.'
    );
  }

  status = deriveInspectionStatus(
    Boolean(localizerEntry),
    localizationMs !== null,
    defectBoxes.length
  );

  const totalEnd = process.hrtime.bigint();
  const totalMs = Number(
    (Number(totalEnd - totalStart) / 1e6).toFixed(2)
  );

  emitStage(
    'generating_report',
    'Generating inspection report',
    'completed',
    `Inspection record compiled in ${totalMs} ms.`,
    totalMs
  );

  return {
    analysis: originalAnalysis,
    qualityGateTriggered: false,
    stageTrace,
    inference: {
      status,
      defectCategory,
      confidence,
      classProbabilities,
      defectBoxes,
      localizationMode,
      annotatedImageUrl,
      materialPrediction,
      materialConfidence,
      materialStatus,
      materialProbabilities,
      stageTrace,
      timings: {
        preprocessingMs: originalAnalysis.preprocessingMs,
        classificationMs,
        localizationMs,
        materialMs,
        totalMs,
      },
      enhancedImageUrl,
      enhancementApplied,
      enhancementMethod,
      enhancementNote,
      modelSnapshot,
      errorMessage,
    },
  };
}

export async function verifyModelInference(
  modelId: ModelSlotId,
  imageBuffer: Buffer
): Promise<{
  ok: boolean;
  modelId: ModelSlotId;
  filename: string;
  inputName: string;
  inputShape: number[];
  inputLayout: string;
  outputShapes: Record<string, number[]>;
  latencyMs: number;
  verificationType: 'real_image_sample';
  predictionSummary: string;
  models: ModelMetadata[];
}> {
  await initializeModels(false);

  const entry = sessionCache.get(modelId);

  if (!entry) {
    const meta = metadataCache.get(modelId);
    throw new Error(
      meta?.loadError ||
      `Model ${modelId} is not present in models/.`
    );
  }

  const inputName = entry.session.inputNames[0];
  if (!inputName) throw new Error('Model has no input tensor name.');

  try {
    const result = await runSampleInference(entry, modelId, imageBuffer);
    recordTelemetry(modelId, 'Inference Successful');
    const models = await initializeModels(false);

    return {
      ok: true,
      modelId,
      filename: entry.meta.filename,
      inputName,
      inputShape: [...result.inputTensor.dims],
      inputLayout: entry.inputLayout,
      outputShapes: result.outputShapes,
      latencyMs: result.latencyMs,
      verificationType: 'real_image_sample',
      predictionSummary: result.predictionSummary,
      models,
    };
  } catch (err) {
    const msg = err instanceof Error
      ? err.message
      : 'ONNX test inference failed.';

    recordTelemetry(modelId, 'Inference Failed', msg);
    throw new Error(msg);
  }
}

export async function benchmarkLoadedModel(
  modelId: ModelSlotId,
  runs = 20
): Promise<BenchmarkResult> {
  await initializeModels(false);

  const entry = sessionCache.get(modelId);

  if (!entry) {
    throw new Error(
      `Model ${modelId} is not loaded. Place its .onnx file in models/ first.`
    );
  }

  if (!Number.isInteger(runs) || runs < 1) {
    throw new Error('Benchmark runs must be a positive integer.');
  }

  const inputName = entry.session.inputNames[0];
  if (!inputName) throw new Error('Model has no input tensor name.');

  const data = new Float32Array(
    3 * entry.inputHeight * entry.inputWidth
  );

  const tensor = createInputTensor(
    data,
    entry.inputHeight,
    entry.inputWidth,
    entry.inputLayout
  );

  const warmupRuns = 5;

  for (let i = 0; i < warmupRuns; i++) {
    await entry.session.run({
      [inputName]: tensor,
    });
  }

  const latencies: number[] = [];

  for (let i = 0; i < runs; i++) {
    const t0 = process.hrtime.bigint();

    await entry.session.run({
      [inputName]: tensor,
    });

    const t1 = process.hrtime.bigint();
    latencies.push(Number(t1 - t0) / 1e6);
  }

  latencies.sort((a, b) => a - b);

  const mean =
    latencies.reduce((a, b) => a + b, 0) / latencies.length;

  const p50 = latencies[
    Math.floor(latencies.length * 0.5)
  ];

  const p95 = latencies[
    Math.min(
      latencies.length - 1,
      Math.floor(latencies.length * 0.95)
    )
  ];

  const mem = process.memoryUsage();

  return {
    modelId,
    filename: entry.meta.filename,
    warmupRuns,
    measuredRuns: runs,
    meanLatencyMs: Number(mean.toFixed(2)),
    p50LatencyMs: Number(p50.toFixed(2)),
    p95LatencyMs: Number(p95.toFixed(2)),
    minLatencyMs: Number(latencies[0].toFixed(2)),
    maxLatencyMs: Number(
      latencies[latencies.length - 1].toFixed(2)
    ),
    memoryRssMb: Number(
      (mem.rss / (1024 * 1024)).toFixed(1)
    ),
    heapUsedMb: Number(
      (mem.heapUsed / (1024 * 1024)).toFixed(1)
    ),
  };
}
