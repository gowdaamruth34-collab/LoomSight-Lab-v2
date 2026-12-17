export type AppTab =
  | 'dashboard'
  | 'inspect'
  | 'results'
  | 'research'
  | 'models'
  | 'history'
  | 'settings';

export type RoiStatus = 'ready' | 'adjusting' | 'unacceptable';

export type ImageConditionLabel =
  | 'Standard'
  | 'Low Brightness'
  | 'High Brightness'
  | 'Uneven Illumination'
  | 'Blurry'
  | 'High Noise'
  | 'Unstable'
  | 'Low Coverage';

export type SectionStatus =
  | 'Defect Detected'
  | 'AI Candidate Detections (Not Verified)'
  | 'No Defect Detected (Not Certified)'
  | 'Inspection Inconclusive'
  | 'Poor Image Quality'
  | 'Unsupported'
  | 'Normal'
  | 'Defective'
  | 'Needs Review'
  | 'Processing'
  | 'Model Pending'
  | 'Analysis Failed';

export type ModelSlotId =
  | 'defect_classifier_cond'
  | 'defect_localizer'
  | 'material_classifier';

export type QualitySeverity = 'pass' | 'minor_warning' | 'severe_failure';

export interface QualityIssue {
  code:
    | 'UNEVEN_ILLUMINATION'
    | 'SHADOW_DETECTED'
    | 'HARSH_LIGHT'
    | 'LOW_BRIGHTNESS'
    | 'HIGH_BRIGHTNESS'
    | 'BLURRY'
    | 'HIGH_NOISE'
    | 'LOW_RESOLUTION'
    | 'LOW_COVERAGE'
    | 'OFF_CENTER'
    | 'UNSTABLE'
    | 'HAND_INTRUSION';
  severity: 'minor' | 'severe';
  title: string;
  explanation: string;
  affectedRegion: string | null;
  suggestions: string[];
}

export interface EnhancementRecommendation {
  appropriate: boolean;
  reason: string;
  method: string | null;
}

export interface FabricColorSummary {
  name: string;
  hex: string;
  rgb: [number, number, number];
  lightingNote: string;
}

export interface QualityMetrics {
  brightness: number; // 0 - 255 mean luminance
  sharpness: number; // Laplacian variance
  blurScore: number; // 0 - 100 normalized blur index (higher = blurrier)
  noiseEstimate: number; // Immerkaer sigma estimate
  lightingUniformity: number; // 0 - 1 (1 = perfectly uniform)
  illuminationSpread: number; // maxBlock - minBlock luminance delta
  shadowRegion: string | null; // e.g., 'bottom-right corner'
  fabricCoverage: number; // 0 - 1 fraction of ROI cells with fabric texture
  centerOffsetRatio: number; // 0 - 1 distance of texture centroid from ROI center
  motionDelta: number; // mean abs pixel delta vs previous frame
  skinIntrusionRatio: number; // 0 - 1 skin-tone intrusion heuristic in ROI
  resolution: {
    width: number;
    height: number;
  };
  fabricColor?: FabricColorSummary;
  imageCondition: ImageConditionLabel;
  qualitySeverity: QualitySeverity;
  roiStatus: RoiStatus;
  guidanceMessage: string;
  guidanceCode: string;
  rejectionReasons: string[];
  issues: QualityIssue[];
  enhancementRecommendation: EnhancementRecommendation;
}

export interface CalibrationSettings {
  brightnessMin: number;
  brightnessMax: number;
  brightnessSevereMin: number;
  brightnessSevereMax: number;
  sharpnessMin: number;
  sharpnessSevereMin: number;
  blurMax: number;
  noiseMax: number;
  noiseSevereMax: number;
  uniformityMin: number;
  uniformitySevereMin: number;
  coverageMin: number;
  centerOffsetMax: number;
  motionMax: number;
  skinMax: number;
  minResolutionWidth: number;
  minResolutionHeight: number;
  stableDurationMs: number;
  confidenceThreshold: number;
  duplicateHammingThreshold: number;
  autoCaptureEnabled: boolean;
  voiceGuidanceEnabled: boolean;
  voiceCooldownMs: number;
  allowIlluminationCorrection: boolean;
}

export type InspectionStageId =
  | 'received'
  | 'quality_assessment'
  | 'preprocessing'
  | 'material_identification'
  | 'defect_detection'
  | 'defect_localization'
  | 'generating_report';

export type InspectionStageState = 'pending' | 'active' | 'completed' | 'skipped' | 'warning' | 'failed';

export interface InspectionStageEvent {
  stage: InspectionStageId;
  label: string;
  state: InspectionStageState;
  detail: string;
  elapsedMs?: number;
}

export type MaterialStatus =
  | 'Identified'
  | 'Experimental Prediction'
  | 'Unknown / Needs Review'
  | 'Model Pending'
  | 'Analysis Failed';

export interface DefectBox {
  regionNumber: number;
  label: string;
  confidence: number;
  locationDescription: string;
  sourceType?: 'bbox' | 'segmentation';
  x: number; // normalized [0, 1] left
  y: number; // normalized [0, 1] top
  width: number; // normalized [0, 1]
  height: number; // normalized [0, 1]
}

export interface ProcessingTimings {
  preprocessingMs: number;
  classificationMs: number | null;
  localizationMs: number | null;
  materialMs: number | null;
  totalMs: number;
}

export interface ClassProbability {
  label: string;
  probability: number;
}

export type ActualDefectGroundTruth =
  | 'unreviewed'
  | 'broken_end'
  | 'hole'
  | 'oil_spot'
  | 'multiple'
  | 'defect_free';

export type BoxReviewVerdict = 'unreviewed' | 'match' | 'false_positive';

export interface SectionVerification {
  groundTruth: ActualDefectGroundTruth;
  boxVerdicts: BoxReviewVerdict[];
  missedDefects: number;
  notes: string;
  verifiedAt: string | null;
}

export type VisualDefectLabel = 'stain' | 'hole' | 'broken_end' | 'oil_spot';

export interface VisualInspectionFinding {
  regionNumber: number;
  label: VisualDefectLabel;
  displayName: string;
  confidence: number;
  x: number; // normalized [0, 1] left
  y: number; // normalized [0, 1] top
  width: number; // normalized [0, 1]
  height: number; // normalized [0, 1]
  reason: string;
}

export interface VisualInspectionResult {
  provider: string;
  analyzedAt: string;
  annotatedImageUrl: string | null;
  findings: VisualInspectionFinding[];
  materialAssessment: string | null;
  summary: string;
  modelDiagnosticNote: string;
  latencyMs: number;
}

export interface SectionRecord {
  id: string;
  sessionId: string;
  sectionIndex: number;
  capturedAt: string;
  source: 'webcam' | 'upload';
  originalFilename: string;
  originalImageUrl: string;
  enhancedImageUrl: string | null;
  enhancementApplied: boolean;
  enhancementMethod: string | null;
  enhancementNote: string | null;
  annotatedImageUrl: string | null;
  dhash: string;
  qualityMetrics: QualityMetrics;
  uploadWarning: string | null;
  status: SectionStatus;
  defectCategory: string | null;
  confidence: number | null;
  classProbabilities: ClassProbability[];
  defectBoxes: DefectBox[];
  localizationMode?: 'bounding_box' | 'segmentation' | 'none' | 'pending';
  materialPrediction: string | null;
  materialConfidence: number | null;
  materialStatus?: MaterialStatus;
  materialProbabilities?: ClassProbability[];
  visualInspection?: VisualInspectionResult | null;
  stageTrace?: InspectionStageEvent[];
  timings: ProcessingTimings;
  modelSnapshot: {
    classifier: string;
    localizer: string;
    material: string;
  };
  verification?: SectionVerification;
  errorMessage: string | null;
}

export interface SessionSummary {
  totalSections: number;
  analyzedSections: number;
  noDefectDetectedSections: number;
  normalSections: number;
  defectiveSections: number;
  needsReviewSections: number;
  pendingSections: number;
  failedSections: number;
  totalLocalizedDetections: number;
  totalConfirmedDefects: number;
  defectBreakdown: Record<string, number>;
  avgProcessingMs: number | null;
}

export interface InspectionSession {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  durationMs: number;
  cameraLabel: string | null;
  operatorNote: string;
  sections: SectionRecord[];
  summary: SessionSummary;
}

export interface ModelMetadata {
  id: ModelSlotId;
  filename: string;
  title: string;
  purpose: string;
  architecture: string;
  format: 'ONNX';
  location: string;
  exists: boolean;
  loaded: boolean;
  fileStatus: 'Missing' | 'Found';
  loadStatus: 'Not Loaded' | 'Loaded' | 'Failed';
  structuralStatus: 'Not Checked' | 'Verified' | 'Failed';
  realInferenceStatus: 'Not Tested' | 'Succeeded' | 'Failed';
  accuracyStatus: 'Not Independently Evaluated' | 'Independently Evaluated';
  sizeBytes: number | null;
  parameterCount: number | null;
  inputDimensions: (number | string)[] | null;
  inputName: string | null;
  inputLayout: 'NCHW' | 'NHWC' | 'Unknown';
  outputNames: string[];
  outputDimensions: Record<string, (number | string)[]>;
  preprocessingRequirements: string;
  classMapping: Array<{ id: number; name: string }>;
  expectedClasses: string[];
  supportedClasses: string[];
  trainingStatus: 'Trained & Exported' | 'Missing / Not Trained';
  validationStatus: 'Structurally Verified' | 'Validation Failed' | 'Pending';
  integrationStatus:
    | 'Loaded; structure verified, accuracy not evaluated'
    | 'Pending Model File'
    | 'Load Error'
    | 'Structure validation failed'
    | 'Candidate; not active';
  lastInferenceStatus: 'Not Run' | 'Inference Successful' | 'Inference Failed';
  lastInferenceAt: string | null;
  lastError: string | null;
  requirements: string[];
  loadError: string | null;
}

export interface DashboardStats {
  totalSessions: number;
  totalSections: number;
  analyzedSections: number;
  noDefectDetectedSections: number;
  normalSections: number;
  defectiveSections: number;
  needsReviewSections: number;
  pendingSections: number;
  failedSections: number;
  totalLocalizedDetections: number;
  totalConfirmedDefects: number;
  mostFrequentDefect: { label: string; count: number } | null;
  avgProcessingMs: number | null;
  models: ModelMetadata[];
  recentSessions: InspectionSession[];
}

export interface ArchitectureMetricRow {
  architecture: string;
  conditionMode: 'Standard Baseline' | 'Condition-Aware';
  testSplit: 'Standard Test' | 'Varying Conditions Test' | 'Independent Real-World Test';
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  modelSizeMb: number;
  parametersMillions: number;
  inferenceTimeMs: number;
  perClass: Array<{
    className: string;
    precision: number;
    recall: number;
    f1Score: number;
    support: number;
  }>;
  confusionMatrix: {
    labels: string[];
    matrix: number[][];
  };
}

export interface MaterialEvaluationRow {
  material: string;
  architecture: string;
  conditionMode: 'Standard Baseline' | 'Condition-Aware';
  testSplit: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  sampleCount: number;
}

export interface LocalizationMetricsSummary {
  architecture: string;
  mAP50: number;
  mAP50_95: number;
  meanIoU: number | null;
  evaluatedImages: number | null;
}

export interface ExperimentResultsPayload {
  available: boolean;
  sourceFile: string;
  datasetAudit: {
    datasetPath: string;
    totalImages: number;
    classes: Array<{ name: string; count: number }>;
    duplicatesRemoved: number;
    corruptedRemoved: number;
    splitCounts: {
      train: number;
      val: number;
      testStandard: number;
      testVarying: number;
      testIndependent?: number;
    };
  } | null;
  results: ArchitectureMetricRow[];
  conditionBreakdown: Array<{
    condition: string;
    standardModelAcc: number;
    conditionAwareAcc: number;
    sampleCount: number;
  }>;
  materialEvaluations?: MaterialEvaluationRow[];
  localizationMetrics?: LocalizationMetricsSummary | null;
  localizationMetricsSource?: string | null;
  generatedAt: string | null;
  seed: number | null;
  message: string;
}

export interface BenchmarkResult {
  modelId: ModelSlotId;
  filename: string;
  warmupRuns: number;
  measuredRuns: number;
  meanLatencyMs: number;
  p50LatencyMs: number;
  p95LatencyMs: number;
  minLatencyMs: number;
  maxLatencyMs: number;
  memoryRssMb: number;
  heapUsedMb: number;
}
