import { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Cpu,
  FlaskConical,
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
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const authHeaders = (json = false): Record<string, string> => ({
    ...(json ? { 'Content-Type': 'application/json' } : {}),
    ...(adminToken ? { Authorization: `Bearer ${adminToken}` } : {}),
  });

  const handleReload = async () => {
    setBusy('reload');
    setError(null);
    try {
      await onReloadModels(adminToken);
      setMessage('Active model files rescanned. Structural status is separate from sample inference and accuracy.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Model reload failed.');
    } finally {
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
    const confirmed = window.confirm(
      `Promote candidate ${candidate.id} to active ${candidate.modelId}? The existing active model and sidecar will be backed up first.`
    );
    if (!confirmed) return;

    setBusy(`promote-${candidate.id}`);
    setError(null);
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
          Without a configured token, management actions are limited to loopback requests.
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
              <div className="flex flex-wrap gap-2">
                <button
                  onClick={() => void verifyCandidate(candidate)}
                  disabled={busy !== null || !sampleImage}
                  className="px-3 py-1.5 text-xs border border-slate-300 rounded hover:bg-slate-50 disabled:opacity-50"
                >
                  {busy === `candidate-${candidate.id}` ? 'Testing...' : 'Test with Sample Image'}
                </button>
                <button
                  onClick={() => void promoteCandidate(candidate)}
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
