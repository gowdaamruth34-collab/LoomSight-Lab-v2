import { useEffect, useState } from 'react';
import { RotateCcw, Save } from 'lucide-react';
import type { CalibrationSettings } from '../types/inspection';

interface SettingsViewProps {
  settings: CalibrationSettings;
  onSaveSettings: (next: Partial<CalibrationSettings>) => Promise<void>;
  onResetSettings: () => Promise<void>;
}

export function SettingsView({
  settings,
  onSaveSettings,
  onResetSettings,
}: SettingsViewProps) {
  const [draft, setDraft] = useState<CalibrationSettings>(settings);
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    setDraft(settings);
  }, [settings]);

  const handleSave = async () => {
    setSaving(true);
    setNotice(null);
    try {
      await onSaveSettings(draft);
      setNotice('Inspection quality thresholds and assistant preferences saved.');
    } catch (err) {
      setNotice(err instanceof Error ? err.message : 'Failed to save settings.');
    } finally {
      setSaving(false);
    }
  };

  const handleReset = async () => {
    setSaving(true);
    setNotice(null);
    try {
      await onResetSettings();
      setNotice('Calibration thresholds restored to industrial defaults.');
    } finally {
      setSaving(false);
    }
  };

  const numericFields: Array<{
    key: keyof CalibrationSettings;
    label: string;
    step?: number;
    hint: string;
  }> = [
    { key: 'brightnessMin', label: 'Minor Min Brightness (0–255)', hint: 'Triggers minor low-light warning' },
    { key: 'brightnessSevereMin', label: 'Severe Min Brightness (0–255)', hint: 'Recommends recapture (underexposed)' },
    { key: 'brightnessMax', label: 'Minor Max Brightness (0–255)', hint: 'Triggers minor overexposure warning' },
    { key: 'brightnessSevereMax', label: 'Severe Max Brightness (0–255)', hint: 'Recommends recapture (washed out)' },
    { key: 'uniformityMin', label: 'Minor Lighting Uniformity (0–1)', step: 0.02, hint: 'Below this triggers shadow/lighting warning' },
    { key: 'uniformitySevereMin', label: 'Severe Lighting Uniformity (0–1)', step: 0.02, hint: 'Below this recommends recapture' },
    { key: 'sharpnessMin', label: 'Minor Min Sharpness (Laplacian)', hint: 'Triggers slight blur warning' },
    { key: 'sharpnessSevereMin', label: 'Severe Min Sharpness (Laplacian)', hint: 'Below this recommends recapture' },
    { key: 'blurMax', label: 'Maximum Blur Index (0–100)', hint: 'Lower requires sharper focus' },
    { key: 'noiseMax', label: 'Minor Max Sensor Noise (σ)', hint: 'Immerkaer noise warning ceiling' },
    { key: 'noiseSevereMax', label: 'Severe Max Sensor Noise (σ)', hint: 'Above this recommends recapture' },
    { key: 'coverageMin', label: 'Minimum Fabric Coverage (0–1)', step: 0.05, hint: 'Required texture occupancy in ROI' },
    { key: 'centerOffsetMax', label: 'Max Center Offset Ratio (0–1)', step: 0.02, hint: 'Max drift from ROI center' },
    { key: 'motionMax', label: 'Max Frame Motion Delta', step: 0.5, hint: 'Stability threshold before capture' },
    { key: 'stableDurationMs', label: 'Auto-Capture Hold Duration (ms)', step: 100, hint: 'Steady green duration required' },
    { key: 'confidenceThreshold', label: 'Confidence Review Threshold (0–1)', step: 0.05, hint: 'Below this marks Needs Review' },
    { key: 'duplicateHammingThreshold', label: 'Duplicate dHash Distance Limit', step: 1, hint: 'Prevents duplicate section captures' },
    { key: 'voiceCooldownMs', label: 'Voice Guidance Cooldown (ms)', step: 200, hint: 'Minimum pause between spoken prompts' },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Inspection & Calibration Settings
          </h1>
          <p className="text-xs text-slate-600 mt-1">
            Configure minor vs severe image quality thresholds, illumination correction, auto-capture timing, and confidence gating.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            onClick={() => void handleReset()}
            disabled={saving}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset Defaults
          </button>
          <button
            onClick={() => void handleSave()}
            disabled={saving}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700"
          >
            <Save className="w-3.5 h-3.5" />
            {saving ? 'Saving...' : 'Save Settings'}
          </button>
        </div>
      </div>

      {notice && (
        <div className="p-3 rounded-lg bg-blue-50 border border-blue-200 text-xs text-blue-900">
          {notice}
        </div>
      )}

      <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-5">
        <div className="flex flex-wrap gap-6 border-b border-slate-100 pb-4">
          <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-800 cursor-pointer">
            <input
              type="checkbox"
              checked={draft.autoCaptureEnabled}
              onChange={(e) => setDraft({ ...draft, autoCaptureEnabled: e.target.checked })}
              className="rounded border-slate-300"
            />
            Enable Automatic Capture when ROI is Stable Green
          </label>
          <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-800 cursor-pointer">
            <input
              type="checkbox"
              checked={draft.voiceGuidanceEnabled}
              onChange={(e) => setDraft({ ...draft, voiceGuidanceEnabled: e.target.checked })}
              className="rounded border-slate-300"
            />
            Enable Voice Assistant Guidance (Web Speech API)
          </label>
          <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-800 cursor-pointer">
            <input
              type="checkbox"
              checked={draft.allowIlluminationCorrection}
              onChange={(e) =>
                setDraft({ ...draft, allowIlluminationCorrection: e.target.checked })
              }
              className="rounded border-slate-300"
            />
            Allow Optional Safe Illumination Normalization (Preserves Original)
          </label>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {numericFields.map((field) => (
            <div key={field.key} className="space-y-1">
              <label
                htmlFor={field.key}
                className="block text-xs font-medium text-slate-800"
              >
                {field.label}
              </label>
              <input
                id={field.key}
                type="number"
                step={field.step ?? 1}
                value={draft[field.key] as number}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    [field.key]: Number(e.target.value),
                  })
                }
                className="w-full px-3 py-2 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-lg focus:outline-none focus:border-blue-600"
              />
              <span className="block text-[11px] text-slate-500">{field.hint}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
