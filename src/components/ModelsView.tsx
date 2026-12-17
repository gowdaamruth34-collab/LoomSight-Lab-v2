import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Cpu,
  FlaskConical,
  Lock,
  RefreshCw,
  Upload,
} from 'lucide-react';
import type { BenchmarkResult, ModelMetadata, ModelSlotId } from '../types/inspection';
import { apiFetch } from '../utils/api';

interface ModelsViewProps {
  models: ModelMetadata[];
  unregisteredFiles: string[];
  onReloadModels: (adminToken?: string) => Promise<void>;
}

interface VerifyResult {
  modelId: ModelSlotId;
  filename: string;
  inputName: string;
  inputShape: number[];
  inputLayout: string;
  outputShapes: Record<string, number[]>;
  latencyMs: number;
  predictionSummary: string;
  accuracyStatus: string;
}

interface ModelCandidate {
  id: string;
  modelId: ModelSlotId;
  createdAt: string;
  structuralStatus: 'Verified' | 'Failed';
  accuracyStatus?: 'Not Independently Evaluated' | 'Independently Evaluated';
  structure?: {
    inputDimensions: (number | string)[];
    inputLayout: string;
    outputDimensions: Record<string, (number | string)[]>;
    classMapping: Array<{ id: number; name: string }>;
    preprocessingRequirements: string;
  };
  realInferenceStatus: 'Not Tested' | 'Succeeded' | 'Failed';
  lastInferenceAt: string | null;
  lastInference?: {
    predictionSummary: string;
    latencyMs: number;
  };
  lastError: string | null;
  promotedAt: string | null;
}

const MODEL_IDS: ModelSlotId[] = [
  'defect_classifier_cond',
  'defect_localizer',
  'material_classifier',
];

// TEMPORARY DIRECT LOCALIZER UPLOADER — safe to remove after Phase 2 verification
interface DirectLocalizerDiskStatus {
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

interface DirectLocalizerUploadResult {
  ok: boolean;
  replacedExistingFiles: string[];
  files: {
    onnx: { filename: string; sizeBytes: number; matchesExpectedSize: boolean };
    metadata: { filename: string; sizeBytes: number; matchesExpectedSize: boolean };
  };
  structure: {
    architecture: string;
    inputName: string | null;
    inputDimensions: (number | string)[];
    inputLayout: string;
    outputNames: string[];
    outputDimensions: Record<string, (number | string)[]>;
    classMapping: Array<{ id: number; name: string }>;
  };
  localizerModel: ModelMetadata | null;
}

const DIRECT_ONNX_NAME = 'defect_localizer_finetuned.onnx';
const DIRECT_META_NAME = 'defect_localizer_finetuned.meta.json';
const DIRECT_OVERWRITE_CONFIRM = 'REPLACE_EXISTING_LOCALIZER';

export function ModelsView({
  models,
  unregisteredFiles,
  onReloadModels,
}: ModelsViewProps) {
  const [adminToken, setAdminToken] = useState('');
  const [candidateModelId, setCandidateModelId] = useState<ModelSlotId>('defect_localizer');
  const [onnxFile, setOnnxFile] = useState<File | null>(null);
  const [metadataFile, setMetadataFile] = useState<File | null>(null);
  const [sampleImage, setSampleImage] = useState<File | null>(null);
  const [candidates, setCandidates] = useState<ModelCandidate[]>([]);
  const [verifications, setVerifications] = useState<Record<string, VerifyResult>>({});
  const [benchmarks, setBenchmarks] = useState<Record<string, BenchmarkResult>>({});
  const [busy, setBusy] = useState<string | null>(null);
  const [confirmPromoteId, setConfirmPromoteId] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // TEMPORARY DIRECT LOCALIZER UPLOADER state
  const [directOnnxFile, setDirectOnnxFile] = useState<File | null>(null);
  const [directMetaFile, setDirectMetaFile] = useState<File | null>(null);
  const [directDiskStatus, setDirectDiskStatus] =
    useState<DirectLocalizerDiskStatus | null>(null);
  const [directOverwriteConfirmed, setDirectOverwriteConfirmed] = useState(false);
  const [directUploadProgress, setDirectUploadProgress] = useState<string | null>(null);
  const [directUploadResult, setDirectUploadResult] =
    useState<DirectLocalizerUploadResult | null>(null);

  const authHeaders = (json = false): Record<string, string> => ({
    ...(json ? { 'Content-Type': 'application/json' } : {}),
    ...(adminToken ? { Authorization: `Bearer ${adminToken}` } : {}),
  });

  const parseJsonPayload = async <T,>(
    res: Response,
    actionLabel: string
  ): Promise<T> => {
    const contentType = res.headers.get('content-type') || '';
    const rawText = await res.text();
    let parsed: unknown = null;
    if (rawText) {
      try {
        parsed = JSON.parse(rawText);
      } catch {
        throw new Error(
          `${actionLabel} received a non-JSON response (HTTP ${res.status}, ${contentType || 'unknown content type'}). Refresh the page or check the proxy request limit and try again.`
        );
      }
    }
    if (!res.ok) {
      const errObj =
        parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null;
      throw new Error(
        (typeof errObj?.error === 'string' && errObj.error) ||
          `${actionLabel} failed (HTTP ${res.status}).`
      );
    }
    if (!parsed || typeof parsed !== 'object') {
      throw new Error(`${actionLabel} returned an empty or invalid response.`);
    }
    return parsed as T;
  };

  const refreshDirectDiskStatus = useCallback(async () => {
    try {
      const res = await apiFetch('/api/models/direct-localizer-status');
      if (!res.ok) return;
      const parsed = (await res.json().catch(() => null)) as DirectLocalizerDiskStatus | null;
      if (parsed && typeof parsed === 'object' && parsed.onnx && parsed.metadata) {
        setDirectDiskStatus(parsed);
      }
    } catch {
      // ignore initial status fetch error
    }
  }, []);

  useEffect(() => {
    void refreshDirectDiskStatus();
  }, [refreshDirectDiskStatus]);

  const handleReload = async () => {
    setBusy('reload');
    setError(null);
    try {
      await onReloadModels(adminToken);
      await refreshDirectDiskStatus();
      setMessage('Active model files rescanned. Structural status is separate from sample inference and accuracy.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Model reload failed.');
    } finally {
      setBusy(null);
    }
  };

  const handleDirectLocalizerUpload = async () => {
    setError(null);
    setMessage(null);
    setDirectUploadResult(null);
    setDirectUploadProgress(null);

    if (!adminToken.trim()) {
      setError(
        'Enter the configured LOOMSIGHT_MODEL_ADMIN_TOKEN above before uploading directly to models/.'
      );
      return;
    }
    if (!directOnnxFile || !directMetaFile) {
      setError(
        `Select both ${DIRECT_ONNX_NAME} and ${DIRECT_META_NAME} before uploading.`
      );
      return;
    }
    if (directOnnxFile.name !== DIRECT_ONNX_NAME) {
      setError(
        `Unexpected ONNX filename "${directOnnxFile.name}". Must be exactly "${DIRECT_ONNX_NAME}".`
      );
      return;
    }
    if (directMetaFile.name !== DIRECT_META_NAME) {
      setError(
        `Unexpected metadata filename "${directMetaFile.name}". Must be exactly "${DIRECT_META_NAME}".`
      );
      return;
    }

    const targetsExist = Boolean(
      directDiskStatus?.onnx?.exists || directDiskStatus?.metadata?.exists
    );
    if (targetsExist && !directOverwriteConfirmed) {
      setError(
        'Target file(s) already exist in models/. Check the explicit overwrite confirmation box first.'
      );
      return;
    }

    setBusy('direct-upload');
    let uploadId: string | null = null;
    try {
      setDirectUploadProgress('Authorizing upload session...');
      const initRes = await apiFetch('/api/models/direct-localizer-upload/init', {
        method: 'POST',
        headers: authHeaders(true),
        body: JSON.stringify({
          onnxFilename: directOnnxFile.name,
          metaFilename: directMetaFile.name,
          onnxSize: directOnnxFile.size,
          metaSize: directMetaFile.size,
          confirmOverwrite: directOverwriteConfirmed ? DIRECT_OVERWRITE_CONFIRM : undefined,
        }),
      });
      const initData = await parseJsonPayload<{
        ok: boolean;
        uploadId: string;
        chunkSizeBytes: number;
      }>(initRes, 'Upload initialization');

      if (!initData.uploadId) {
        throw new Error('Server did not return a valid upload session ID.');
      }
      uploadId = initData.uploadId;
      const chunkSize = Math.max(256 * 1024, Math.min(initData.chunkSizeBytes || 1024 * 1024, 1024 * 1024));

      setDirectUploadProgress(`Uploading ${DIRECT_META_NAME}...`);
      const metaForm = new FormData();
      metaForm.append('uploadId', uploadId);
      metaForm.append('kind', 'meta');
      metaForm.append('chunkIndex', '0');
      metaForm.append('chunk', directMetaFile, directMetaFile.name);
      const metaRes = await apiFetch('/api/models/direct-localizer-upload/chunk', {
        method: 'POST',
        headers: authHeaders(),
        body: metaForm,
      });
      await parseJsonPayload<{ ok: boolean }>(metaRes, 'Metadata upload');

      const totalChunks = Math.ceil(directOnnxFile.size / chunkSize);
      for (let idx = 0; idx < totalChunks; idx += 1) {
        const start = idx * chunkSize;
        const end = Math.min(directOnnxFile.size, start + chunkSize);
        setDirectUploadProgress(
          `Uploading ${DIRECT_ONNX_NAME} (part ${idx + 1} of ${totalChunks})...`
        );
        const chunkForm = new FormData();
        chunkForm.append('uploadId', uploadId);
        chunkForm.append('kind', 'onnx');
        chunkForm.append('chunkIndex', String(idx));
        chunkForm.append('chunk', directOnnxFile.slice(start, end), `${DIRECT_ONNX_NAME}.part${idx}`);
        const chunkRes = await apiFetch('/api/models/direct-localizer-upload/chunk', {
          method: 'POST',
          headers: authHeaders(),
          body: chunkForm,
        });
        await parseJsonPayload<{ ok: boolean }>(chunkRes, `ONNX part ${idx + 1}`);
      }

      setDirectUploadProgress('Validating ONNX tensors and activating in models/...');
      const commitRes = await apiFetch('/api/models/direct-localizer-upload/commit', {
        method: 'POST',
        headers: authHeaders(true),
        body: JSON.stringify({
          uploadId,
          confirmOverwrite: directOverwriteConfirmed ? DIRECT_OVERWRITE_CONFIRM : undefined,
        }),
      });
      const result = await parseJsonPayload<
        DirectLocalizerUploadResult & { diskStatus?: DirectLocalizerDiskStatus }
      >(commitRes, 'Direct localizer activation');
      uploadId = null;

      if (
        !result.ok ||
        !result.files?.onnx ||
        !result.files?.metadata ||
        !result.structure
      ) {
        throw new Error(
          'Activation response was incomplete and did not contain verified ONNX metadata.'
        );
      }

      setDirectUploadResult(result);
      if (result.diskStatus?.onnx && result.diskStatus?.metadata) {
        setDirectDiskStatus(result.diskStatus);
      } else {
        await refreshDirectDiskStatus();
      }
      await onReloadModels(adminToken);
      setDirectOverwriteConfirmed(false);
      setMessage(
        `Verified and activated ${DIRECT_ONNX_NAME} (${result.files.onnx.sizeBytes.toLocaleString()} bytes) and ${DIRECT_META_NAME} (${result.files.metadata.sizeBytes.toLocaleString()} bytes) directly in models/.`
      );
    } catch (err) {
      if (uploadId) {
        void apiFetch('/api/models/direct-localizer-upload/abort', {
          method: 'POST',
          headers: authHeaders(true),
          body: JSON.stringify({ uploadId }),
        }).catch(() => {});
      }
      setError(err instanceof Error ? err.message : 'Direct localizer upload failed.');
    } finally {
      setDirectUploadProgress(null);
      setBusy(null);
    }
  };

  const refreshCandidates = async () => {
    setError(null);
    try {
      const res = await apiFetch('/api/models/candidates', {
        headers: authHeaders(),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Could not load model candidates.');
      setCandidates(data.candidates as ModelCandidate[]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load model candidates.');
    }
  };

  const uploadCandidate = async () => {
    if (!onnxFile || !metadataFile) {
      setError('Choose both a candidate ONNX file and its matching JSON metadata sidecar.');
      return;
    }
    setBusy('upload');
    setMessage(null);
    setError(null);
    try {
      const form = new FormData();
      form.append('modelId', candidateModelId);
      form.append('onnx', onnxFile);
      form.append('metadata', metadataFile);
      const res = await apiFetch('/api/models/upload', {
        method: 'POST',
        headers: authHeaders(),
        body: form,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Candidate upload failed.');
      setCandidates((current) => [
        data.candidate as ModelCandidate,
        ...current.filter((item) => item.id !== data.candidate.id),
      ]);
      setMessage(
        `Candidate ${data.candidate.id} stored separately. Structural checks passed; it is not active and has not been independently accuracy-evaluated.`
      );
      setOnnxFile(null);
      setMetadataFile(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Candidate upload failed.');
    } finally {
      setBusy(null);
    }
  };

  const verifyActiveModel = async (modelId: ModelSlotId) => {
    if (!sampleImage) {
      setError('Choose a real image sample before running inference verification.');
      return;
    }
    setBusy(`verify-${modelId}`);
    setError(null);
    try {
      const form = new FormData();
      form.append('modelId', modelId);
      form.append('image', sampleImage);
      const res = await apiFetch('/api/models/verify', {
        method: 'POST',
        headers: authHeaders(),
        body: form,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Sample inference failed.');
      setVerifications((current) => ({ ...current, [modelId]: data as VerifyResult }));
      setMessage('Real-image sample inference completed. This is not an accuracy evaluation.');
      await onReloadModels(adminToken);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Sample inference failed.');
    } finally {
      setBusy(null);
    }
  };

  const verifyCandidate = async (candidate: ModelCandidate) => {
    if (!sampleImage) {
      setError('Choose a real image sample before testing a candidate.');
      return;
    }
    setBusy(`candidate-${candidate.id}`);
    setError(null);
    try {
      const form = new FormData();
      form.append('image', sampleImage);
      const res = await apiFetch(
        `/api/models/candidates/${candidate.modelId}/${candidate.id}/verify`,
        {
          method: 'POST',
          headers: authHeaders(),
          body: form,
        }
      );
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Candidate sample inference failed.');
      setCandidates((current) =>
        current.map((item) =>
          item.id === candidate.id ? { ...item, ...data.candidate } : item
        )
      );
      setMessage(`${data.predictionSummary} Accuracy remains unevaluated.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Candidate sample inference failed.');
      await refreshCandidates();
    } finally {
      setBusy(null);
    }
  };

  const promoteCandidate = async (candidate: ModelCandidate) => {
    if (
      candidate.structuralStatus !== 'Verified' ||
      candidate.realInferenceStatus !== 'Succeeded' ||
      candidate.accuracyStatus !== 'Independently Evaluated'
    ) {
      setError('Candidate promotion requires structural checks, real-image inference, and independent evaluation status.');
      return;
    }

    setBusy(`promote-${candidate.id}`);
    setError(null);
    setConfirmPromoteId(null);
    try {
      const res = await apiFetch(
        `/api/models/candidates/${candidate.modelId}/${candidate.id}/promote`,
        {
          method: 'POST',
          headers: authHeaders(true),
          body: JSON.stringify({ confirmation: 'PROMOTE' }),
        }
      );
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Candidate promotion failed.');
      setMessage(
        `Candidate promoted. Previous files backed up to ${data.backupDirectory}.`
      );
      await onReloadModels(adminToken);
      await refreshCandidates();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Candidate promotion failed.');
    } finally {
      setBusy(null);
    }
  };

  const handleBenchmark = async (modelId: ModelSlotId) => {
    setBusy(`benchmark-${modelId}`);
    setError(null);
    try {
      const res = await apiFetch('/api/models/benchmark', {
        method: 'POST',
        headers: authHeaders(true),
        body: JSON.stringify({ modelId, runs: 20 }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Latency test failed.');
      setBenchmarks((current) => ({ ...current, [modelId]: data as BenchmarkResult }));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Latency test failed.');
    } finally {
      setBusy(null);
    }
  };

  const activeCount = models.filter((model) => model.loaded).length;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            ONNX Model Registry & Integration Audit
          </h1>
          <p className="text-xs text-slate-600 mt-1">
            {activeCount} / {models.length || 3} models loaded. File presence, loadability, structure,
            real-image sample inference, and independent accuracy evaluation are reported separately.
          </p>
        </div>
        <button
          onClick={() => void handleReload()}
          disabled={busy !== null}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 whitespace-nowrap"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${busy === 'reload' ? 'animate-spin' : ''}`} />
          Rescan Active Models
        </button>
      </div>

      <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
        <label className="block text-xs font-medium text-slate-700">
          Model admin token
          <input
            type="password"
            autoComplete="off"
            value={adminToken}
            onChange={(event) => setAdminToken(event.target.value)}
            placeholder="Required only when LOOMSIGHT_MODEL_ADMIN_TOKEN is configured"
            className="mt-1 block w-full max-w-xl rounded border border-slate-300 px-3 py-2 text-sm"
          />
        </label>
        <p className="text-[11px] text-slate-500">
          Without a configured token, management actions are limited to loopback requests (direct localizer upload always requires <span className="font-mono">LOOMSIGHT_MODEL_ADMIN_TOKEN</span>).
        </p>
        {message && (
          <div className="p-3 rounded-lg bg-emerald-50 border border-emerald-200 text-xs text-emerald-900">
            {message}
          </div>
        )}
        {error && (
          <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-xs text-red-900 flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {/* TEMPORARY DIRECT LOCALIZER UPLOADER — safe to remove after Phase 2 verification */}
      <section className="bg-amber-50/50 border border-amber-300 rounded-lg p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <Lock className="w-4 h-4 text-amber-800 shrink-0" />
              <h2 className="text-base font-semibold text-slate-900">
                Temporary Direct-to-Active Localizer Uploader
              </h2>
            </div>
            <p className="mt-1 text-xs text-slate-700">
              Transfers the original PC model pair (<span className="font-mono">{DIRECT_ONNX_NAME}</span> &amp;{' '}
              <span className="font-mono">{DIRECT_META_NAME}</span>) atomically into active{' '}
              <span className="font-mono">models/</span> after Bearer token auth, size checks, class-order validation, and ONNX tensor verification. Remove after Phase 2 verification.
            </p>
          </div>
          <span
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-mono shrink-0 border ${
              directDiskStatus?.adminTokenConfigured
                ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                : 'bg-red-50 text-red-800 border-red-200'
            }`}
          >
            {directDiskStatus?.adminTokenConfigured
              ? 'Server Admin Token: Configured'
              : 'Server Admin Token: Not Set'}
          </span>
        </div>

        {directDiskStatus?.onnx && directDiskStatus?.metadata && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
            <div className="p-2.5 rounded bg-white border border-amber-200 font-mono">
              <div className="text-slate-500 font-sans text-[11px]">Active ONNX on disk</div>
              <div className="mt-0.5 text-slate-900">
                {directDiskStatus.onnx.exists
                  ? `${directDiskStatus.onnx.filename} (${directDiskStatus.onnx.sizeBytes?.toLocaleString()} bytes)`
                  : `${directDiskStatus.onnx.filename} (Missing — expected ${directDiskStatus.onnx.expectedBytes.toLocaleString()} bytes)`}
              </div>
            </div>
            <div className="p-2.5 rounded bg-white border border-amber-200 font-mono">
              <div className="text-slate-500 font-sans text-[11px]">Active Metadata on disk</div>
              <div className="mt-0.5 text-slate-900">
                {directDiskStatus.metadata.exists
                  ? `${directDiskStatus.metadata.filename} (${directDiskStatus.metadata.sizeBytes?.toLocaleString()} bytes; expected ${directDiskStatus.metadata.expectedBytes.toLocaleString()})`
                  : `${directDiskStatus.metadata.filename} (Missing)`}
              </div>
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 items-end">
          <label className="text-xs text-slate-700">
            Exact file: <span className="font-mono">{DIRECT_ONNX_NAME}</span>
            <input
              type="file"
              accept=".onnx"
              onChange={(event) => {
                setDirectOnnxFile(event.target.files?.[0] || null);
                setDirectUploadResult(null);
              }}
              className="mt-1 block w-full text-xs"
            />
            {directOnnxFile && (
              <span className="block mt-1 font-mono text-[11px] text-slate-600">
                {directOnnxFile.name} · {directOnnxFile.size.toLocaleString()} bytes
              </span>
            )}
          </label>
          <label className="text-xs text-slate-700">
            Exact file: <span className="font-mono">{DIRECT_META_NAME}</span>
            <input
              type="file"
              accept=".json"
              onChange={(event) => {
                setDirectMetaFile(event.target.files?.[0] || null);
                setDirectUploadResult(null);
              }}
              className="mt-1 block w-full text-xs"
            />
            {directMetaFile && (
              <span className="block mt-1 font-mono text-[11px] text-slate-600">
                {directMetaFile.name} · {directMetaFile.size.toLocaleString()} bytes
              </span>
            )}
          </label>
          <div className="flex flex-wrap gap-2">
            <button
              onClick={() => void handleDirectLocalizerUpload()}
              disabled={busy !== null}
              className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 disabled:opacity-50"
            >
              <Upload className="w-3.5 h-3.5" />
              {busy === 'direct-upload' ? 'Validating & Installing...' : 'Upload to Active models/'}
            </button>
            <button
              onClick={() => void handleReload()}
              disabled={busy !== null}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${busy === 'reload' ? 'animate-spin' : ''}`} />
              Rescan Active Models
            </button>
          </div>
        </div>

        {directUploadProgress && (
          <div className="p-2.5 rounded bg-white border border-amber-200 text-xs font-mono text-slate-700">
            {directUploadProgress}
          </div>
        )}

        {(directDiskStatus?.onnx?.exists || directDiskStatus?.metadata?.exists) && (
          <label className="flex items-start gap-2 text-xs text-amber-950 cursor-pointer bg-white/80 border border-amber-200 rounded p-2.5">
            <input
              type="checkbox"
              checked={directOverwriteConfirmed}
              onChange={(event) => setDirectOverwriteConfirmed(event.target.checked)}
              className="mt-0.5 rounded border-amber-400"
            />
            <span>
              Explicitly replace existing target file(s) in <span className="font-mono">models/</span>:{' '}
              <span className="font-mono font-medium">
                {[
                  directDiskStatus?.onnx?.exists ? DIRECT_ONNX_NAME : null,
                  directDiskStatus?.metadata?.exists ? DIRECT_META_NAME : null,
                ]
                  .filter(Boolean)
                  .join(', ')}
              </span>
              . Existing files are never overwritten silently.
            </span>
          </label>
        )}

        {directUploadResult?.files?.onnx && directUploadResult?.files?.metadata && (
          <div className="p-3.5 rounded-lg bg-emerald-50 border border-emerald-200 text-xs text-emerald-950 space-y-1.5">
            <div className="font-semibold">
              Direct Activation Verified (Runtime Loaded: {directUploadResult.localizerModel?.loaded ? 'Yes' : 'No'})
            </div>
            <div className="font-mono text-[11px]">
              ONNX: {directUploadResult.files.onnx.filename} — {directUploadResult.files.onnx.sizeBytes.toLocaleString()} bytes{' '}
              {directUploadResult.files.onnx.matchesExpectedSize ? '(matches 12,622,233 bytes)' : '(differs from 12,622,233 bytes)'}
            </div>
            <div className="font-mono text-[11px]">
              Metadata: {directUploadResult.files.metadata.filename} — {directUploadResult.files.metadata.sizeBytes.toLocaleString()} bytes{' '}
              {directUploadResult.files.metadata.matchesExpectedSize ? '(matches 1,255 bytes)' : '(differs from 1,255 bytes)'}
            </div>
            {directUploadResult.structure && (
              <>
                <div className="font-mono text-[11px]">
                  Input: {directUploadResult.structure.inputName} [{directUploadResult.structure.inputDimensions.join(', ')}] ({directUploadResult.structure.inputLayout}) | Outputs:{' '}
                  {Object.entries(directUploadResult.structure.outputDimensions || {})
                    .map(([name, dims]) => `${name}: [${dims.join(', ')}]`)
                    .join(' | ')}
                </div>
                <div className="font-mono text-[11px]">
                  Class order: {(directUploadResult.structure.classMapping || []).map(({ id, name }) => `${id}=${name}`).join(', ')}
                </div>
              </>
            )}
          </div>
        )}
      </section>

      <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">Versioned Candidate Upload</h2>
          <p className="mt-1 text-xs text-slate-600">
            Upload a matching ONNX/JSON pair to a separate candidate directory. Active model files are never overwritten by upload.
          </p>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 items-end">
          <label className="text-xs text-slate-600">
            Model slot
            <select
              value={candidateModelId}
              onChange={(event) => setCandidateModelId(event.target.value as ModelSlotId)}
              className="mt-1 block w-full rounded border border-slate-300 px-3 py-2 text-sm"
            >
              {MODEL_IDS.map((id) => <option key={id} value={id}>{id}</option>)}
            </select>
          </label>
          <label className="text-xs text-slate-600">
            Candidate ONNX
            <input
              type="file"
              accept=".onnx"
              onChange={(event) => setOnnxFile(event.target.files?.[0] || null)}
              className="mt-1 block w-full text-xs"
            />
          </label>
          <label className="text-xs text-slate-600">
            Matching metadata JSON
            <input
              type="file"
              accept=".json"
              onChange={(event) => setMetadataFile(event.target.files?.[0] || null)}
              className="mt-1 block w-full text-xs"
            />
          </label>
          <button
            onClick={() => void uploadCandidate()}
            disabled={busy !== null}
            className="inline-flex items-center justify-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 disabled:opacity-50"
          >
            <Upload className="w-3.5 h-3.5" />
            {busy === 'upload' ? 'Validating Candidate...' : 'Upload Candidate'}
          </button>
        </div>
        <div className="flex flex-col sm:flex-row sm:items-center gap-3 border-t border-slate-100 pt-3">
          <label className="text-xs text-slate-600">
            Real image sample for inference
            <input
              type="file"
              accept="image/jpeg,image/png,.jpg,.jpeg,.png"
              onChange={(event) => setSampleImage(event.target.files?.[0] || null)}
              className="mt-1 block w-full text-xs"
            />
          </label>
          <button
            onClick={() => void refreshCandidates()}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 border border-slate-300 rounded-lg hover:bg-slate-50"
          >
            Refresh Candidates
          </button>
        </div>
      </section>

      {candidates.length > 0 && (
        <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
          <h2 className="text-base font-semibold text-slate-900">Versioned Candidates</h2>
          {candidates.map((candidate) => (
            <div key={candidate.id} className="border border-slate-200 rounded p-3 space-y-2">
              <div className="flex flex-wrap justify-between gap-2 text-xs">
                <span className="font-mono text-slate-800">
                  {candidate.modelId} / {candidate.id}
                </span>
                <span className="text-slate-600">
                  Structure: {candidate.structuralStatus} | Sample inference: {candidate.realInferenceStatus} | Accuracy: {candidate.accuracyStatus || 'Not Independently Evaluated'}
                </span>
              </div>
              <div className="text-[11px] text-slate-600">
                {candidate.structure?.classMapping.map(({ id, name }) => `${id}=${name}`).join(', ')}
              </div>
              {candidate.lastInference?.predictionSummary && (
                <div className="text-xs text-slate-700">{candidate.lastInference.predictionSummary}</div>
              )}
              {candidate.lastError && (
                <div className="text-xs text-red-700">{candidate.lastError}</div>
              )}
              <div className="flex flex-wrap gap-2 items-center">
                <button
                  onClick={() => void verifyCandidate(candidate)}
                  disabled={busy !== null || !sampleImage}
                  className="px-3 py-1.5 text-xs border border-slate-300 rounded hover:bg-slate-50 disabled:opacity-50"
                >
                  {busy === `candidate-${candidate.id}` ? 'Testing...' : 'Test with Sample Image'}
                </button>
                {confirmPromoteId === candidate.id ? (
                  <div className="inline-flex flex-wrap items-center gap-2 rounded border border-amber-300 bg-amber-50 px-2.5 py-1 text-xs">
                    <span className="text-amber-950 font-medium">
                      Backup current active model and promote {candidate.id}?
                    </span>
                    <button
                      onClick={() => void promoteCandidate(candidate)}
                      disabled={busy !== null}
                      className="px-2.5 py-1 text-xs font-medium text-white bg-amber-700 rounded hover:bg-amber-800 disabled:opacity-40"
                    >
                      Confirm Promotion
                    </button>
                    <button
                      onClick={() => setConfirmPromoteId(null)}
                      disabled={busy !== null}
                      className="px-2 py-1 text-xs text-slate-700 hover:text-slate-900"
                    >
                      Cancel
                    </button>
                  </div>
                ) : (
                  <button
                    onClick={() => setConfirmPromoteId(candidate.id)}
                    disabled={
                      busy !== null ||
                      candidate.structuralStatus !== 'Verified' ||
                      candidate.realInferenceStatus !== 'Succeeded' ||
                      candidate.accuracyStatus !== 'Independently Evaluated'
                    }
                    className="px-3 py-1.5 text-xs font-medium text-white bg-amber-700 rounded hover:bg-amber-800 disabled:opacity-40"
                  >
                    {busy === `promote-${candidate.id}`
                      ? 'Promoting...'
                      : candidate.accuracyStatus === 'Independently Evaluated'
                        ? 'Explicitly Promote'
                        : 'Promotion Locked'}
                  </button>
                )}
              </div>
            </div>
          ))}
        </section>
      )}

      {unregisteredFiles.length > 0 && (
        <div className="p-3 rounded-lg bg-amber-50 border border-amber-200 text-xs text-amber-900">
          Unregistered ONNX file(s) in <span className="font-mono">models/</span>:{' '}
          <span className="font-mono">{unregisteredFiles.join(', ')}</span>.
        </div>
      )}

      <div className="space-y-4">
        {models.map((model) => {
          const verification = verifications[model.id];
          const benchmark = benchmarks[model.id];
          const outputSummary = model.outputNames.length > 0
            ? model.outputNames.map((name) => {
                const dims = model.outputDimensions?.[name];
                return dims ? `${name}: [${dims.join(', ')}]` : name;
              }).join(' | ')
            : 'No output graph metadata available';

          return (
            <section key={model.id} className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-100 pb-3">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-base font-semibold text-slate-900">{model.title}</h2>
                    {model.loaded ? (
                      <span className="inline-flex items-center gap-1 text-xs text-emerald-700">
                        <CheckCircle2 className="w-3.5 h-3.5" /> Loaded
                      </span>
                    ) : model.exists ? (
                      <span className="inline-flex items-center gap-1 text-xs text-red-700">
                        <AlertTriangle className="w-3.5 h-3.5" /> Not usable
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-xs text-amber-700">
                        <Clock className="w-3.5 h-3.5" /> File missing
                      </span>
                    )}
                  </div>
                  <p className="text-xs text-slate-600 mt-1">{model.purpose}</p>
                </div>
                <div className="flex flex-wrap gap-2">
                  <button
                    onClick={() => void verifyActiveModel(model.id)}
                    disabled={busy !== null || !model.loaded || !sampleImage}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs border border-slate-300 rounded hover:bg-slate-50 disabled:opacity-40"
                  >
                    <FlaskConical className="w-3.5 h-3.5" />
                    {busy === `verify-${model.id}` ? 'Testing...' : 'Test Real Image'}
                  </button>
                  <button
                    onClick={() => void handleBenchmark(model.id)}
                    disabled={busy !== null || !model.loaded}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs border border-slate-300 rounded hover:bg-slate-50 disabled:opacity-40"
                  >
                    <Cpu className="w-3.5 h-3.5" />
                    {busy === `benchmark-${model.id}` ? 'Timing...' : 'Latency Only'}
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
                <div>
                  <div className="text-slate-500">File</div>
                  <div className="mt-0.5 text-slate-900">{model.fileStatus}: {model.location}</div>
                </div>
                <div>
                  <div className="text-slate-500">Runtime load</div>
                  <div className="mt-0.5 text-slate-900">{model.loadStatus}</div>
                </div>
                <div>
                  <div className="text-slate-500">Structural verification</div>
                  <div className="mt-0.5 text-slate-900">{model.structuralStatus}</div>
                </div>
                <div>
                  <div className="text-slate-500">Real-image inference</div>
                  <div className="mt-0.5 text-slate-900">{model.realInferenceStatus}</div>
                </div>
                <div>
                  <div className="text-slate-500">Independent accuracy evaluation</div>
                  <div className="mt-0.5 text-slate-900">{model.accuracyStatus}</div>
                </div>
                <div>
                  <div className="text-slate-500">Input tensor</div>
                  <div className="mt-0.5 font-mono text-slate-900">
                    {model.inputDimensions
                      ? `${model.inputName}: [${model.inputDimensions.join(', ')}] (${model.inputLayout})`
                      : 'Unavailable'}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Output tensor</div>
                  <div className="mt-0.5 font-mono text-slate-900 break-all">{outputSummary}</div>
                </div>
                <div>
                  <div className="text-slate-500">Class IDs (sidecar order)</div>
                  <div className="mt-0.5 font-mono text-slate-900">
                    {model.classMapping.map(({ id, name }) => `${id}=${name}`).join(', ') || 'No valid class metadata'}
                  </div>
                </div>
                <div className="sm:col-span-2 lg:col-span-4">
                  <div className="text-slate-500">Preprocessing</div>
                  <div className="mt-0.5 font-mono text-[11px] text-slate-800">
                    {model.preprocessingRequirements}
                  </div>
                </div>
              </div>

              {(model.loadError || model.lastError) && (
                <div className="p-2.5 rounded border border-red-200 bg-red-50 text-xs text-red-900">
                  {model.lastError || model.loadError}
                </div>
              )}

              {!model.exists && (
                <div className="p-3 rounded bg-slate-50 border border-slate-200 space-y-1 text-xs text-slate-700">
                  <div className="font-semibold text-slate-900">Training & export requirements:</div>
                  {model.requirements.map((requirement) => <div key={requirement}>{requirement}</div>)}
                </div>
              )}

              {verification && (
                <div className="p-3 rounded bg-blue-50 border border-blue-200 text-xs text-blue-950 space-y-1">
                  <div className="font-semibold">Real-image sample inference; not an accuracy evaluation</div>
                  <div>{verification.predictionSummary}</div>
                  <div>Input: {verification.inputName} [{verification.inputShape.join(', ')}] ({verification.inputLayout})</div>
                  <div>
                    Outputs: {Object.entries(verification.outputShapes)
                      .map(([name, dims]) => `${name}: [${dims.join(', ')}]`).join(' | ')}
                  </div>
                </div>
              )}

              {benchmark && (
                <div className="p-3 rounded bg-slate-50 border border-slate-200 text-xs text-slate-800 grid grid-cols-2 sm:grid-cols-5 gap-2">
                  <div>Mean: {benchmark.meanLatencyMs} ms</div>
                  <div>P50: {benchmark.p50LatencyMs} ms</div>
                  <div>P95: {benchmark.p95LatencyMs} ms</div>
                  <div>Min/Max: {benchmark.minLatencyMs}/{benchmark.maxLatencyMs} ms</div>
                  <div>Latency-only synthetic input</div>
                </div>
              )}
            </section>
          );
        })}
      </div>
    </div>
  );
}
