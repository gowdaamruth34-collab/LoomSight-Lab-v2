import { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Camera,
  Cpu,
  FileCheck2,
  FlaskConical,
  History,
  Menu,
  Settings,
  X,
} from 'lucide-react';
import type {
  AppTab,
  CalibrationSettings,
  DashboardStats,
  ExperimentResultsPayload,
  InspectionSession,
  ModelMetadata,
} from './types/inspection';
import { apiFetch } from './utils/api';
import { DashboardView } from './components/DashboardView';
import { InspectView } from './components/InspectView';
import { ResultsView } from './components/ResultsView';
import { ResearchView } from './components/ResearchView';
import { ModelsView } from './components/ModelsView';
import { HistoryView } from './components/HistoryView';
import { SettingsView } from './components/SettingsView';

const NAV_ITEMS: Array<{ id: AppTab; label: string; icon: typeof Activity }> = [
  { id: 'dashboard', label: 'Dashboard', icon: Activity },
  { id: 'inspect', label: 'Inspect', icon: Camera },
  { id: 'results', label: 'Results', icon: FileCheck2 },
  { id: 'research', label: 'Research', icon: FlaskConical },
  { id: 'models', label: 'Models', icon: Cpu },
  { id: 'history', label: 'Inspection History', icon: History },
  { id: 'settings', label: 'Settings', icon: Settings },
];

const FALLBACK_SETTINGS: CalibrationSettings = {
  brightnessMin: 55,
  brightnessMax: 215,
  brightnessSevereMin: 28,
  brightnessSevereMax: 238,
  sharpnessMin: 65,
  sharpnessSevereMin: 28,
  blurMax: 62,
  noiseMax: 22,
  noiseSevereMax: 34,
  uniformityMin: 0.62,
  uniformitySevereMin: 0.36,
  coverageMin: 0.45,
  centerOffsetMax: 0.28,
  motionMax: 14,
  skinMax: 0.14,
  minResolutionWidth: 480,
  minResolutionHeight: 360,
  stableDurationMs: 1200,
  confidenceThreshold: 0.65,
  duplicateHammingThreshold: 6,
  autoCaptureEnabled: true,
  voiceGuidanceEnabled: true,
  voiceCooldownMs: 3200,
  allowIlluminationCorrection: true,
};

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>('inspect');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [dashboard, setDashboard] = useState<DashboardStats | null>(null);
  const [sessions, setSessions] = useState<InspectionSession[]>([]);
  const [activeSession, setActiveSession] = useState<InspectionSession | null>(null);
  const [models, setModels] = useState<ModelMetadata[]>([]);
  const [unregisteredFiles, setUnregisteredFiles] = useState<string[]>([]);
  const [settings, setSettings] = useState<CalibrationSettings>(FALLBACK_SETTINGS);
  const [research, setResearch] = useState<
    (ExperimentResultsPayload & {
      datasetsDetected?: { defects: string[]; localization: string[]; material: string[] };
    }) | null
  >(null);
  const [loadingInit, setLoadingInit] = useState(true);
  const [loadingResearch, setLoadingResearch] = useState(false);
  const [appError, setAppError] = useState<string | null>(null);

  const refreshDashboardAndSessions = useCallback(async () => {
    try {
      const [dashRes, sessRes] = await Promise.all([
        apiFetch('/api/dashboard'),
        apiFetch('/api/sessions'),
      ]);
      if (dashRes.ok) {
        const dashData = (await dashRes.json()) as DashboardStats;
        setDashboard(dashData);
        setModels(dashData.models);
      }
      if (sessRes.ok) {
        const sessList = (await sessRes.json()) as InspectionSession[];
        setSessions(sessList);
        setActiveSession((prev) => {
          if (!prev) return sessList[0] || null;
          return sessList.find((s) => s.id === prev.id) || sessList[0] || null;
        });
      }
    } catch (err) {
      setAppError(
        err instanceof Error
          ? `Server connection issue: ${err.message}`
          : 'Unable to reach LoomSight Lab backend.'
      );
    }
  }, []);

  const refreshModels = useCallback(async (adminToken?: string) => {
    try {
      setAppError(null);
      const res = await apiFetch('/api/models/reload', {
        method: 'POST',
        headers: adminToken
          ? { Authorization: `Bearer ${adminToken}` }
          : undefined,
      });
      if (res.ok) {
        const data = await res.json();
        setModels(data.models as ModelMetadata[]);
        setUnregisteredFiles((data.unregisteredFiles as string[]) || []);
        await refreshDashboardAndSessions();
      } else {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.error || 'Model reload was rejected.');
      }
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to reload ONNX models.';
      setAppError(message);
      throw new Error(message);
    }
  }, [refreshDashboardAndSessions]);

  const refreshResearch = useCallback(async () => {
    setLoadingResearch(true);
    try {
      setAppError(null);
      const res = await apiFetch('/api/research');
      if (res.ok) {
        setResearch(await res.json());
      }
    } catch (err) {
      setAppError(err instanceof Error ? err.message : 'Failed to load research metrics.');
    } finally {
      setLoadingResearch(false);
    }
  }, []);

  useEffect(() => {
    const bootstrap = async () => {
      try {
        const [dashRes, sessRes, modRes, setRes, resRes] = await Promise.all([
          apiFetch('/api/dashboard'),
          apiFetch('/api/sessions'),
          apiFetch('/api/models'),
          apiFetch('/api/settings'),
          apiFetch('/api/research'),
        ]);
        if (dashRes.ok) setDashboard(await dashRes.json());
        if (sessRes.ok) {
          const sessList = (await sessRes.json()) as InspectionSession[];
          setSessions(sessList);
          if (sessList.length > 0) setActiveSession(sessList[0]);
        }
        if (modRes.ok) {
          const m = await modRes.json();
          setModels(m.models || []);
          setUnregisteredFiles(m.unregisteredFiles || []);
        }
        if (setRes.ok) setSettings(await setRes.json());
        if (resRes.ok) setResearch(await resRes.json());
      } catch (err) {
        setAppError(
          err instanceof Error
            ? `Failed to connect to inspection server: ${err.message}`
            : 'Failed to connect to inspection server.'
        );
      } finally {
        setLoadingInit(false);
      }
    };
    void bootstrap();
  }, []);

  const handleCreateSession = useCallback(
    async (cameraLabel?: string): Promise<InspectionSession> => {
      setAppError(null);
      const res = await apiFetch('/api/sessions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cameraLabel }),
      });
      if (!res.ok) {
        throw new Error('Failed to create inspection session.');
      }
      const created = (await res.json()) as InspectionSession;
      setActiveSession(created);
      await refreshDashboardAndSessions();
      return created;
    },
    [refreshDashboardAndSessions]
  );

  const handleSessionUpdated = useCallback(
    (updated: InspectionSession) => {
      setActiveSession(updated);
      setSessions((prev) => {
        const idx = prev.findIndex((s) => s.id === updated.id);
        if (idx >= 0) {
          const copy = [...prev];
          copy[idx] = updated;
          return copy;
        }
        return [updated, ...prev];
      });
      void refreshDashboardAndSessions();
    },
    [refreshDashboardAndSessions]
  );

  const handleDeleteSession = useCallback(
    async (sessionId: string) => {
      try {
        setAppError(null);
        const res = await apiFetch(`/api/sessions/${sessionId}`, { method: 'DELETE' });
        if (res.ok) {
          if (activeSession?.id === sessionId) {
            setActiveSession(null);
          }
          await refreshDashboardAndSessions();
        }
      } catch (err) {
        setAppError(err instanceof Error ? err.message : 'Failed to delete session.');
      }
    },
    [activeSession?.id, refreshDashboardAndSessions]
  );

  const handleUpdateSettings = useCallback(async (patch: Partial<CalibrationSettings>) => {
    const res = await apiFetch('/api/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    });
    if (!res.ok) {
      const data = await res.json();
      throw new Error(data.error || 'Failed to update settings.');
    }
    setSettings((await res.json()) as CalibrationSettings);
  }, []);

  const handleResetSettings = useCallback(async () => {
    try {
      setAppError(null);
      const res = await apiFetch('/api/settings', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reset: true }),
      });
      if (res.ok) {
        setSettings((await res.json()) as CalibrationSettings);
      }
    } catch (err) {
      setAppError(err instanceof Error ? err.message : 'Failed to reset settings.');
    }
  }, []);

  const handleOpenSession = (sessionId: string) => {
    const found = sessions.find((s) => s.id === sessionId);
    if (found) {
      setActiveSession(found);
      setActiveTab('results');
    }
  };

  const handleStartNewInspection = async () => {
    try {
      setAppError(null);
      await handleCreateSession();
      setActiveTab('inspect');
    } catch (err) {
      setAppError(
        err instanceof Error
          ? `Could not start new inspection session (${err.message}). Please retry.`
          : 'Could not start new inspection session.'
      );
    }
  };

  const activeNavLabel = NAV_ITEMS.find((n) => n.id === activeTab)?.label || 'Inspect';

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Desktop Left Sidebar */}
      <aside className="hidden md:flex md:w-60 md:flex-col md:fixed md:inset-y-0 bg-white border-r border-slate-200 no-print">
        <div className="h-14 flex items-center px-5 border-b border-slate-200">
          <span className="text-base font-bold tracking-tight text-slate-900 font-display whitespace-nowrap">
            LoomSight Lab
          </span>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-2.5 px-3 py-2.5 text-sm font-medium rounded-lg transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-200 text-xs text-slate-500 space-y-1">
          <div className="font-medium text-slate-700">ONNX Runtime Status</div>
          <div className="font-mono tabular-nums">
            {models.filter((m) => m.loaded).length} / {models.length || 3} Models Active
          </div>
        </div>
      </aside>

      {/* Mobile Navigation Drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 md:hidden flex no-print">
          <div
            className="fixed inset-0 bg-slate-900/50"
            onClick={() => setMobileNavOpen(false)}
          />
          <div className="relative w-64 max-w-[80vw] bg-white h-full border-r border-slate-200 flex flex-col">
            <div className="h-14 flex items-center justify-between px-4 border-b border-slate-200">
              <span className="text-base font-bold font-display text-slate-900">
                LoomSight Lab
              </span>
              <button
                onClick={() => setMobileNavOpen(false)}
                aria-label="Close navigation menu"
                className="p-1.5 text-slate-500"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="p-3 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    onClick={() => {
                      setActiveTab(item.id);
                      setMobileNavOpen(false);
                    }}
                    className={`w-full flex items-center gap-2.5 px-3 py-2.5 text-sm font-medium rounded-lg ${
                      active
                        ? 'bg-slate-900 text-white'
                        : 'text-slate-700 hover:bg-slate-100'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </div>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 md:pl-60 flex flex-col min-w-0">
        {/* Clean Top Header Bar */}
        <header className="h-14 bg-white border-b border-slate-200 px-4 sm:px-6 flex items-center justify-between gap-4 sticky top-0 z-30 no-print">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation menu"
              className="md:hidden p-1.5 -ml-1.5 text-slate-700 hover:bg-slate-100 rounded-lg"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="text-xs text-slate-500 truncate">
              <span className="font-medium text-slate-900">{activeNavLabel}</span>
              {activeSession && (
                <span className="hidden sm:inline font-mono">
                  {' '}
                  · {activeSession.id} ({activeSession.sections.length} sections)
                </span>
              )}
            </div>
          </div>

          <button
            onClick={() => void handleStartNewInspection()}
            className="px-3.5 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 transition-colors whitespace-nowrap shrink-0"
          >
            New Inspection
          </button>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-7xl w-full mx-auto">
          {appError && (
            <div className="mb-5 flex items-center justify-between gap-3 px-4 py-3 bg-red-50 border border-red-200 rounded-lg text-xs text-red-900 no-print">
              <div className="flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 shrink-0 text-red-700" />
                <span>{appError}</span>
              </div>
              <button
                onClick={() => setAppError(null)}
                className="font-medium text-red-700 hover:text-red-900 shrink-0"
              >
                Dismiss
              </button>
            </div>
          )}
          {activeTab === 'dashboard' && (
            <DashboardView
              stats={dashboard}
              loading={loadingInit}
              onNavigate={setActiveTab}
              onOpenSession={handleOpenSession}
              onStartNewInspection={() => void handleStartNewInspection()}
            />
          )}

          {activeTab === 'inspect' && (
            <InspectView
              session={activeSession}
              settings={settings}
              models={models}
              onUpdateSettings={handleUpdateSettings}
              onCreateSession={handleCreateSession}
              onSessionUpdated={handleSessionUpdated}
              onViewResults={() => setActiveTab('results')}
              onOpenModels={() => setActiveTab('models')}
            />
          )}

          {activeTab === 'results' && (
            <ResultsView
              session={activeSession}
              models={models}
              onSessionUpdated={handleSessionUpdated}
              onGoToInspect={() => setActiveTab('inspect')}
            />
          )}

          {activeTab === 'research' && (
            <ResearchView
              research={research}
              loading={loadingResearch}
              onRefresh={() => void refreshResearch()}
            />
          )}

          {activeTab === 'models' && (
            <ModelsView
              models={models}
              unregisteredFiles={unregisteredFiles}
              onReloadModels={refreshModels}
            />
          )}

          {activeTab === 'history' && (
            <HistoryView
              sessions={sessions}
              models={models}
              onOpenSession={handleOpenSession}
              onDeleteSession={handleDeleteSession}
            />
          )}

          {activeTab === 'settings' && (
            <SettingsView
              settings={settings}
              onSaveSettings={handleUpdateSettings}
              onResetSettings={handleResetSettings}
            />
          )}
        </main>
      </div>
    </div>
  );
}
