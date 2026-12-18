import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CameraOff,
  CheckCircle2,
  Clock,
  Download,
  Film,
  Images,
  Loader2,
  RefreshCw,
  Sliders,
  Trash2,
  Upload,
  Volume2,
  VolumeX,
  XCircle,
} from 'lucide-react';
import type {
  CalibrationSettings,
  InspectionSession,
  InspectionStageEvent,
  ModelMetadata,
  QualityMetrics,
  SectionRecord,
} from '../types/inspection';
import {
  DEFAULT_ROI_BOX,
  FrameQualityEvaluator,
  calibrateFromCurrentCameraSample,
  hammingHex,
} from '../utils/cvQuality';
import { apiFetch } from '../utils/api';
import { voiceAssistant } from '../utils/voiceAssistant';
import { StatusLabel } from './StatusLabel';
import {
  countDefectsByLabel,
  formatDefectDisplayName,
  getDefectBoxGeometryMetrics,
  getUnlocalizedClassifierMessage,
  summarizeDefectChecks,
} from '../utils/defects';
import { formatExperimentalMaterialPrediction } from '../utils/material';
import { extractVideoFrames } from '../utils/videoFrameExtractor';
import { BatchSummaryCard } from './BatchSummaryCard';

interface InspectViewProps {
  session: InspectionSession | null;
  settings: CalibrationSettings;
  models: ModelMetadata[];
  onUpdateSettings: (next: Partial<CalibrationSettings>) => Promise<void>;
  onCreateSession: (cameraLabel?: string) => Promise<InspectionSession>;
  onSessionUpdated: (session: InspectionSession) => void;
  onViewResults: () => void;
  onOpenModels: () => void;
}

interface PendingWarningUpload {
  file: File;
  reasons: string[];
  qualityMetrics: QualityMetrics;
  previewDataUrl: string | null;
  message: string;
}

interface RejectedBatchImage {
  name: string;
  file: File;
  reasons: string[];
  message: string;
  qualityMetrics: QualityMetrics | null;
  previewDataUrl: string | null;
}

interface RejectedVideoFrame {
  label: string;
  timestampSec: number;
  filename: string;
  blob: Blob;
  reasons: string[];
  qualityMetrics: QualityMetrics | null;
  previewDataUrl: string | null;
  qualityScore: number;
}

const DEFAULT_STAGE_PIPELINE: InspectionStageEvent[] = [
  {
    stage: 'received',
    label: 'Image received',
    state: 'pending',
    detail: 'Waiting for image upload',
  },
  {
    stage: 'quality_assessment',
    label: 'Image quality assessment',
    state: 'pending',
    detail: 'Queued',
  },
  {
    stage: 'preprocessing',
    label: 'Image preprocessing',
    state: 'pending',
    detail: 'Queued',
  },
  {
    stage: 'material_identification',
    label: 'Material identification',
    state: 'pending',
    detail: 'Queued',
  },
  {
    stage: 'defect_detection',
    label: 'Defect detection',
    state: 'pending',
    detail: 'Queued',
  },
  {
    stage: 'defect_localization',
    label: 'Defect localization',
    state: 'pending',
    detail: 'Queued',
  },
  {
    stage: 'generating_report',
    label: 'Generating inspection report',
    state: 'pending',
    detail: 'Queued',
  },
];

export function InspectView({
  session,
  settings,
  models,
  onUpdateSettings,
  onCreateSession,
  onSessionUpdated,
  onViewResults,
  onOpenModels,
}: InspectViewProps) {
  const [mode, setMode] = useState<'webcam' | 'upload' | 'video'>('webcam');

  // Camera state
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [cameraState, setCameraState] = useState<
    'idle' | 'starting' | 'active' | 'error'
  >('idle');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cameraInitMs, setCameraInitMs] = useState<number | null>(null);

  // Live CV & guidance state
  const [liveMetrics, setLiveMetrics] = useState<QualityMetrics | null>(null);
  const [readyProgress, setReadyProgress] = useState<number>(0);
  const [rejectionLog, setRejectionLog] = useState<string[]>([]);
  const [captureBanner, setCaptureBanner] = useState<string | null>(null);
  const [captureFlash, setCaptureFlash] = useState(false);
  const [retakeTargetId, setRetakeTargetId] = useState<string | null>(null);
  const [processingQueueCount, setProcessingQueueCount] = useState<number>(0);
  const [isAnalyzingAll, setIsAnalyzingAll] = useState(false);

  // Upload & real-time scanning state
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [batchQualityRejections, setBatchQualityRejections] = useState<
    RejectedBatchImage[]
  >([]);
  const [severeOverrideAck, setSevereOverrideAck] = useState(false);
  const [activeUploadPreviewUrl, setActiveUploadPreviewUrl] = useState<
    string | null
  >(null);
  const [activeUploadFilename, setActiveUploadFilename] = useState<
    string | null
  >(null);
  const [uploadStages, setUploadStages] =
    useState<InspectionStageEvent[]>(DEFAULT_STAGE_PIPELINE);
  const [lastInspectedSection, setLastInspectedSection] =
    useState<SectionRecord | null>(null);
  const [lastCameraSection, setLastCameraSection] =
    useState<SectionRecord | null>(null);
  const [cameraPreviewVariant, setCameraPreviewVariant] = useState<
    'visual' | 'localized' | 'original'
  >('localized');
  const [autoCameraVisualMarkup, setAutoCameraVisualMarkup] = useState(true);
  const [cameraScanning, setCameraScanning] = useState(false);
  const [cameraCapturePreviewUrl, setCameraCapturePreviewUrl] = useState<string | null>(null);
  const [cameraVisualInspecting, setCameraVisualInspecting] = useState(false);
  const [cameraVisualInspectError, setCameraVisualInspectError] = useState<string | null>(null);
  const [cameraSessionId, setCameraSessionId] = useState<string | null>(null);
  const [previewVariant, setPreviewVariant] = useState<
    'visual' | 'localized' | 'enhanced' | 'original'
  >('visual');
  const [autoVisualMarkup, setAutoVisualMarkup] = useState(true);
  const [visualInspecting, setVisualInspecting] = useState(false);
  const [visualInspectError, setVisualInspectError] = useState<string | null>(null);
  const [batchProgress, setBatchProgress] = useState<{
    current: number;
    total: number;
    currentName: string;
  } | null>(null);

  // Video upload state
  const [videoProcessing, setVideoProcessing] = useState(false);
  const [videoProgress, setVideoProgress] = useState<string | null>(null);
  const [videoError, setVideoError] = useState<string | null>(null);
  const [videoQualityRejections, setVideoQualityRejections] = useState<
    RejectedVideoFrame[]
  >([]);
  const [videoPreviewUrl, setVideoPreviewUrl] = useState<string | null>(null);
  const [videoFilename, setVideoFilename] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const liveMultiFileInputRef = useRef<HTMLInputElement | null>(null);
  const videoInputRef = useRef<HTMLInputElement | null>(null);
  const [pendingWarningUpload, setPendingWarningUpload] =
    useState<PendingWarningUpload | null>(null);

  useEffect(() => {
    return () => {
      if (activeUploadPreviewUrl) {
        URL.revokeObjectURL(activeUploadPreviewUrl);
      }
    };
  }, [activeUploadPreviewUrl]);

  useEffect(() => {
    return () => {
      if (videoPreviewUrl) {
        URL.revokeObjectURL(videoPreviewUrl);
      }
    };
  }, [videoPreviewUrl]);

  useEffect(() => {
    return () => {
      if (cameraCapturePreviewUrl) {
        URL.revokeObjectURL(cameraCapturePreviewUrl);
      }
    };
  }, [cameraCapturePreviewUrl]);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const analysisCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const evaluatorRef = useRef<FrameQualityEvaluator>(
    new FrameQualityEvaluator()
  );
  const timerRef = useRef<number | null>(null);
  const lastCaptureAtRef = useRef<number>(0);
  const lastCapturedHashRef = useRef<string | null>(null);
  const cameraVisualMarkupAttemptedRef = useRef<string | null>(null);
  const capturingLockRef = useRef<boolean>(false);
  const captureFlashTimerRef = useRef<number | null>(null);

  // Every camera start/stop receives a new ID.
  // This prevents an older getUserMedia request from replacing a newer stream.
  const cameraRequestIdRef = useRef<number>(0);

  const speechSupported = voiceAssistant.isSupported();

  const previousSessionIdRef = useRef<string | null>(session?.id ?? null);

  // Keep lastCapturedHash synced with session's latest section, and prevent stale
  // predictions from remaining visible across session switches, deletions, or reanalysis.
  useEffect(() => {
    if (session && session.sections.length > 0) {
      lastCapturedHashRef.current =
        session.sections[session.sections.length - 1].dhash;
    } else {
      lastCapturedHashRef.current = null;
    }

    const nextId = session?.id ?? null;
    const prevId = previousSessionIdRef.current;
    previousSessionIdRef.current = nextId;

    if ((prevId !== null && prevId !== nextId) || nextId === null) {
      setLastInspectedSection(null);
      setLastCameraSection(null);
      setPendingWarningUpload(null);
      setBatchQualityRejections([]);
      setVideoQualityRejections([]);
      setVideoError(null);
      setVisualInspectError(null);
      setUploadError(null);
      setRetakeTargetId(null);
      setActiveUploadFilename(null);
      setActiveUploadPreviewUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return null;
      });
      return;
    }

    if (session) {
      setLastInspectedSection((prev) =>
        prev ? session.sections.find((s) => s.id === prev.id) ?? null : null
      );
      setLastCameraSection((prev) =>
        prev ? session.sections.find((s) => s.id === prev.id) ?? null : null
      );
    }
  }, [session]);

  const stopCamera = useCallback(() => {
    // Invalidate any camera initialization still in progress.
    cameraRequestIdRef.current += 1;

    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => {
        track.onended = null;
        track.stop();
      });
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    evaluatorRef.current.reset();
    voiceAssistant.stop();
    setCameraState('idle');
    setLiveMetrics(null);
    setReadyProgress(0);
  }, []);

  useEffect(() => {
    return () => {
      if (captureFlashTimerRef.current !== null) {
        window.clearTimeout(captureFlashTimerRef.current);
      }
      stopCamera();
    };
  }, [stopCamera]);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;

    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = list.filter((device) => device.kind === 'videoinput');

      setDevices(videoInputs);

      if (videoInputs.length > 0 && !selectedDeviceId) {
        setSelectedDeviceId(videoInputs[0].deviceId);
      }
    } catch {
      // Ignore enumeration failures prior to permission.
    }
  }, [selectedDeviceId]);

  const startCamera = useCallback(
    async (overrideDeviceId?: string) => {
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraState('error');
        setCameraError(
          'Webcam API (navigator.mediaDevices.getUserMedia) is unavailable in this browser.'
        );
        return;
      }

      const targetDevice = overrideDeviceId ?? selectedDeviceId;

      // Stop the previous stream and invalidate previous initialization.
      stopCamera();

      // This request ID identifies this specific camera initialization.
      const requestId = cameraRequestIdRef.current;

      setCameraState('starting');
      setCameraError(null);
      setCameraInitMs(null);

      const t0 = performance.now();
      let newStream: MediaStream | null = null;

      try {
        const constraints: MediaStreamConstraints = {
          audio: false,
          video: targetDevice
            ? {
                deviceId: { exact: targetDevice },
                width: { ideal: 1280 },
                height: { ideal: 720 },
              }
            : {
                facingMode: { ideal: 'environment' },
                width: { ideal: 1280 },
                height: { ideal: 720 },
              },
        };

        newStream = await navigator.mediaDevices.getUserMedia(constraints);

        // A newer start/stop action happened while getUserMedia was pending.
        // Stop this stale stream instead of attaching it to the video element.
        if (requestId !== cameraRequestIdRef.current) {
          newStream.getTracks().forEach((track) => track.stop());
          return;
        }

        streamRef.current = newStream;

        const track = newStream.getVideoTracks()[0];

        if (track) {
          track.onended = () => {
            // Ignore events from an old stream.
            if (
              requestId !== cameraRequestIdRef.current ||
              streamRef.current !== newStream
            ) {
              return;
            }

            setCameraState('error');
            setCameraError(
              'Camera disconnected or stream ended unexpectedly. Click Restart Camera.'
            );

            if (timerRef.current !== null) {
              window.clearInterval(timerRef.current);
              timerRef.current = null;
            }
          };

          const trackSettings = track.getSettings();

          if (trackSettings.deviceId) {
            setSelectedDeviceId(trackSettings.deviceId);
          }
        }

        if (!videoRef.current) {
          throw new Error('Camera preview element is unavailable.');
        }

        videoRef.current.srcObject = newStream;
        await videoRef.current.play();

        // Check again after play(), because another request may have started.
        if (requestId !== cameraRequestIdRef.current) {
          newStream.getTracks().forEach((track) => {
            track.onended = null;
            track.stop();
          });

          if (streamRef.current === newStream) {
            streamRef.current = null;
          }

          return;
        }

        await refreshDevices();

        // Device enumeration is asynchronous too.
        if (requestId !== cameraRequestIdRef.current) {
          return;
        }

        setCameraInitMs(Math.round(performance.now() - t0));
        setCameraState('active');
      } catch (err) {
        // Ignore errors belonging to an outdated camera request.
        if (requestId !== cameraRequestIdRef.current) {
          if (newStream) {
            newStream.getTracks().forEach((track) => {
              track.onended = null;
              track.stop();
            });
          }
          return;
        }

        if (newStream) {
          newStream.getTracks().forEach((track) => {
            track.onended = null;
            track.stop();
          });

          if (streamRef.current === newStream) {
            streamRef.current = null;
          }
        }

        if (videoRef.current) {
          videoRef.current.srcObject = null;
        }

        const msg =
          err instanceof DOMException && err.name === 'NotAllowedError'
            ? 'Camera permission was denied. Allow webcam access in your browser site settings and retry.'
            : err instanceof DOMException && err.name === 'NotFoundError'
              ? 'No camera device detected. Connect a webcam or use Image Upload inspection.'
              : err instanceof Error
                ? err.message
                : 'Failed to initialize camera.';

        setCameraState('error');
        setCameraError(msg);
      }
    },
    [refreshDevices, selectedDeviceId, stopCamera]
  );

  const ensureActiveSession = useCallback(async (): Promise<InspectionSession> => {
    if (session) return session;

    const activeLabel =
      devices.find((device) => device.deviceId === selectedDeviceId)?.label ||
      'Webcam / Upload';

    return await onCreateSession(activeLabel);
  }, [devices, onCreateSession, selectedDeviceId, session]);

  const submitCapturedBlob = useCallback(
    async (
      blob: Blob,
      source: 'webcam' | 'upload',
      options: {
        filename?: string;
        forceConfirm?: boolean;
        allowSevereOverride?: boolean;
        skipDuplicateCheck?: boolean;
        replaceSectionId?: string | null;
      } = {}
    ) => {
      setProcessingQueueCount((count) => count + 1);

      try {
        const activeSess = await ensureActiveSession();
        const form = new FormData();

        form.append('image', blob, options.filename || `section_${Date.now()}.jpg`);
        form.append('source', source);

        if (options.forceConfirm) {
          form.append('forceConfirm', 'true');
          if (options.allowSevereOverride) {
            form.append('allowSevereOverride', 'true');
          }
        }

        if (options.skipDuplicateCheck) {
          form.append('skipDuplicateCheck', 'true');
        }

        if (options.replaceSectionId) {
          form.append('replaceSectionId', options.replaceSectionId);
        }

        const res = await apiFetch(
          `/api/sessions/${activeSess.id}/sections`,
          {
            method: 'POST',
            body: form,
          }
        );

        const data = await res.json().catch(() => ({}));

        if (!res.ok) {
          if (res.status === 409 && data.code === 'DUPLICATE_SECTION') {
            setRejectionLog((prev) => [
              `${new Date().toLocaleTimeString()} · Duplicate section prevented (move fabric to next area).`,
              ...prev.slice(0, 6),
            ]);

            setCaptureBanner(
              'Duplicate section skipped. Move fabric to a new area.'
            );
            return;
          }

          if (res.status === 422 && data.status === 'Poor Image Quality') {
            const reasons = Array.isArray(data.reasons)
              ? data.reasons.join(' ')
              : data.message || 'Image quality did not pass server validation.';
            setCaptureBanner(`Poor image quality: ${reasons}`);
            setRejectionLog((prev) => [
              `${new Date().toLocaleTimeString()} · Poor image quality: ${reasons}`,
              ...prev.slice(0, 6),
            ]);
            return;
          }

          throw new Error(
            data.message || data.error || 'Section upload failed.'
          );
        }

        if (!data.session || !data.section) {
          throw new Error('The server returned an incomplete capture response.');
        }

        onSessionUpdated(data.session as InspectionSession);

        const sec = data.section as SectionRecord;
        lastCapturedHashRef.current = sec.dhash;
        setRetakeTargetId(null);
        setLastCameraSection(sec);
        if (source === 'webcam') {
          setCameraSessionId(activeSess.id);
          setCameraCapturePreviewUrl(null);
          setCameraPreviewVariant(sec.annotatedImageUrl ? 'localized' : 'original');
        }

        setCaptureBanner(
          `Fabric section #${sec.sectionIndex} successfully captured (${sec.status}).`
        );

        voiceAssistant.speak('Fabric section successfully captured.', {
          enabled: settings.voiceGuidanceEnabled,
          cooldownMs: settings.voiceCooldownMs,
          priority: 'high',
        });
      } catch (err) {
        const msg =
          err instanceof Error ? err.message : 'Capture processing failed.';

        setRejectionLog((prev) => [
          `${new Date().toLocaleTimeString()} · ${msg}`,
          ...prev.slice(0, 6),
        ]);
      } finally {
        setProcessingQueueCount((count) => Math.max(0, count - 1));
      }
    },
    [
      ensureActiveSession,
      onSessionUpdated,
      settings.voiceCooldownMs,
      settings.voiceGuidanceEnabled,
    ]
  );

  const captureCurrentRoi = useCallback(
    async (manual: boolean, currentDhash?: string) => {
      const video = videoRef.current;

      if (!video || video.readyState < 2 || capturingLockRef.current) {
        return;
      }

      // Cooldown & duplicate check for auto-capture.
      const now = Date.now();

      if (!manual && now - lastCaptureAtRef.current < 2400) {
        return;
      }

      if (
        !manual &&
        !retakeTargetId &&
        currentDhash &&
        lastCapturedHashRef.current &&
        hammingHex(currentDhash, lastCapturedHashRef.current) <=
          settings.duplicateHammingThreshold
      ) {
        setRejectionLog((prev) => {
          const msg = `${new Date().toLocaleTimeString()} · Same fabric area still in view; shift fabric for next section.`;

          if (prev[0]?.includes('Same fabric area')) {
            return prev;
          }

          return [msg, ...prev.slice(0, 6)];
        });

        return;
      }

      capturingLockRef.current = true;
      lastCaptureAtRef.current = now;

      try {
        if (!captureCanvasRef.current) {
          captureCanvasRef.current = document.createElement('canvas');
        }

        const vw = video.videoWidth;
        const vh = video.videoHeight;

        if (vw === 0 || vh === 0) {
          return;
        }

        const roiX = Math.round(DEFAULT_ROI_BOX.x * vw);
        const roiY = Math.round(DEFAULT_ROI_BOX.y * vh);
        const roiW = Math.round(DEFAULT_ROI_BOX.width * vw);
        const roiH = Math.round(DEFAULT_ROI_BOX.height * vh);

        // Small webcam ROIs lose too much useful fabric detail.
        // Use the complete camera frame when the ROI is below 480 x 360.
        const useFullFrame = roiW < 480 || roiH < 360;
        const sx = useFullFrame ? 0 : roiX;
        const sy = useFullFrame ? 0 : roiY;
        const sw = useFullFrame ? vw : roiW;
        const sh = useFullFrame ? vh : roiH;

        const capCanvas = captureCanvasRef.current;
        capCanvas.width = sw;
        capCanvas.height = sh;

        const ctx = capCanvas.getContext('2d');

        if (!ctx) {
          throw new Error('Unable to prepare the camera capture canvas.');
        }

        ctx.drawImage(video, sx, sy, sw, sh, 0, 0, sw, sh);

        const blob = await new Promise<Blob | null>((resolve) => {
          capCanvas.toBlob(
            (result) => resolve(result),
            'image/jpeg',
            0.92
          );
        });

        if (!blob) {
          throw new Error('Could not create an image from the camera frame.');
        }

        setCameraCapturePreviewUrl(URL.createObjectURL(blob));
        setCameraScanning(true);

        setCaptureFlash(true);
        if (captureFlashTimerRef.current !== null) {
          window.clearTimeout(captureFlashTimerRef.current);
        }
        captureFlashTimerRef.current = window.setTimeout(() => {
          setCaptureFlash(false);
        }, 320);

        // Await the upload so the capture lock remains active until the
        // current capture has finished processing.
        await submitCapturedBlob(blob, 'webcam', {
          filename: `webcam_roi_${Date.now()}.jpg`,
          forceConfirm: manual,
          allowSevereOverride: false,
          skipDuplicateCheck: manual || Boolean(retakeTargetId),
          replaceSectionId: retakeTargetId,
        });
      } catch (err) {
        const msg =
          err instanceof Error ? err.message : 'Camera capture failed.';

        setRejectionLog((prev) => [
          `${new Date().toLocaleTimeString()} · ${msg}`,
          ...prev.slice(0, 6),
        ]);
      } finally {
        capturingLockRef.current = false;
        setCameraScanning(false);
      }
    },
    [
      retakeTargetId,
      settings.duplicateHammingThreshold,
      submitCapturedBlob,
    ]
  );

  // Real-time 10 FPS ROI evaluation loop.
  useEffect(() => {
    if (cameraState !== 'active' || mode !== 'webcam') {
      return;
    }

    if (!analysisCanvasRef.current) {
      analysisCanvasRef.current = document.createElement('canvas');
      analysisCanvasRef.current.width = 192;
      analysisCanvasRef.current.height = 192;
    }

    const tick = () => {
      const video = videoRef.current;
      const canvas = analysisCanvasRef.current;

      if (
        !video ||
        !canvas ||
        video.readyState < 2 ||
        video.videoWidth === 0
      ) {
        return;
      }

      const ctx = canvas.getContext('2d', {
        willReadFrequently: true,
      });

      if (!ctx) return;

      const vw = video.videoWidth;
      const vh = video.videoHeight;

      const sx = Math.round(DEFAULT_ROI_BOX.x * vw);
      const sy = Math.round(DEFAULT_ROI_BOX.y * vh);
      const sw = Math.round(DEFAULT_ROI_BOX.width * vw);
      const sh = Math.round(DEFAULT_ROI_BOX.height * vh);

      ctx.drawImage(video, sx, sy, sw, sh, 0, 0, 192, 192);

      const { metrics, dhash, readyElapsedMs } =
        evaluatorRef.current.evaluateCanvasRoi(
          canvas,
          vw,
          vh,
          settings
        );

      setLiveMetrics(metrics);

      const progress = Math.min(
        100,
        Math.round(
          (readyElapsedMs / settings.stableDurationMs) * 100
        )
      );

      setReadyProgress(
        metrics.roiStatus === 'ready' ? progress : 0
      );

      // Voice guidance synchronized with measured visual instruction.
      if (metrics.guidanceCode !== 'CAPTURING') {
        voiceAssistant.speak(metrics.guidanceMessage, {
          enabled: settings.voiceGuidanceEnabled,
          cooldownMs: settings.voiceCooldownMs,
          priority:
            metrics.guidanceCode === 'HAND_INTRUSION'
              ? 'high'
              : 'normal',
        });
      }

      if (
        settings.autoCaptureEnabled &&
        metrics.roiStatus === 'ready' &&
        readyElapsedMs >= settings.stableDurationMs
      ) {
        void captureCurrentRoi(false, dhash);
      }
    };

    timerRef.current = window.setInterval(tick, 110);

    return () => {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [cameraState, captureCurrentRoi, mode, settings]);

  const handleCalibrateToCamera = async () => {
    if (!liveMetrics) return;

    const calibrated = calibrateFromCurrentCameraSample(
      liveMetrics,
      settings
    );

    await onUpdateSettings(calibrated);

    setCaptureBanner(
      `Thresholds calibrated to current camera (Brightness: ${calibrated.brightnessMin}–${calibrated.brightnessMax}, Sharpness Min: ${calibrated.sharpnessMin}).`
    );
  };

  const applyStageEvent = useCallback((evt: InspectionStageEvent) => {
    setUploadStages((prev) => {
      const idx = prev.findIndex((stage) => stage.stage === evt.stage);

      if (idx < 0) {
        return prev;
      }

      const copy = [...prev];
      copy[idx] = evt;
      return copy;
    });
  }, []);

  const runVisualInspectForSection = useCallback(
    async (
      sessionId: string,
      sec: SectionRecord,
      target: 'upload' | 'camera' = 'upload'
    ): Promise<SectionRecord | null> => {
      if (target === 'camera') {
        setCameraVisualInspecting(true);
        setCameraVisualInspectError(null);
      } else {
        setVisualInspecting(true);
        setVisualInspectError(null);
      }

      try {
        const res = await apiFetch(
          `/api/sessions/${sessionId}/sections/${sec.id}/visual-inspect`,
          { method: 'POST' }
        );
        const data = await res.json().catch(() => ({}));
        if (!res.ok || !data.section || !data.session) {
          throw new Error(
            data.error || data.message || `Visual defect markup failed (HTTP ${res.status}).`
          );
        }

        const updatedSec = data.section as SectionRecord;
        if (target === 'camera') {
          setLastCameraSection(updatedSec);
          if (updatedSec.visualInspection?.annotatedImageUrl) {
            setCameraPreviewVariant('visual');
          }
        } else {
          setLastInspectedSection(updatedSec);
          if (updatedSec.visualInspection?.annotatedImageUrl) {
            setPreviewVariant('visual');
          }
        }

        onSessionUpdated(data.session as InspectionSession);
        return updatedSec;
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Visual defect markup failed.';
        if (target === 'camera') {
          setCameraVisualInspectError(message);
        } else {
          setVisualInspectError(message);
        }
        return null;
      } finally {
        if (target === 'camera') {
          setCameraVisualInspecting(false);
        } else {
          setVisualInspecting(false);
        }
      }
    },
    [onSessionUpdated]
  );

  useEffect(() => {
    const sec = lastCameraSection;
    if (!autoCameraVisualMarkup || !sec || !cameraSessionId) return;
    if (cameraVisualMarkupAttemptedRef.current === sec.id) return;

    cameraVisualMarkupAttemptedRef.current = sec.id;
    void runVisualInspectForSection(cameraSessionId, sec, 'camera');
  }, [
    autoCameraVisualMarkup,
    cameraSessionId,
    lastCameraSection,
    runVisualInspectForSection,
  ]);

  const handleFileUpload = async (
    file: File,
    forceConfirm = false,
    applyEnhancement = false,
    allowSevereOverride = false
  ) => {
    setUploadError(null);
    setVisualInspectError(null);

    const validTypes = [
      'image/jpeg',
      'image/png',
      'image/jpg',
    ];

    const ext = file.name.toLowerCase();

    if (
      !validTypes.includes(file.type) &&
      !ext.endsWith('.jpg') &&
      !ext.endsWith('.jpeg') &&
      !ext.endsWith('.png')
    ) {
      setUploadError(
        'Invalid file format. Only JPG, JPEG, and PNG images are supported.'
      );
      return;
    }

    if (file.size > 15 * 1024 * 1024) {
      setUploadError('File exceeds 15 MB upload limit.');
      return;
    }

    const nextObjectUrl = URL.createObjectURL(file);

    setActiveUploadPreviewUrl((prev) => {
      if (prev) {
        URL.revokeObjectURL(prev);
      }

      return nextObjectUrl;
    });

    setActiveUploadFilename(file.name);
    setLastInspectedSection(null);
    setPendingWarningUpload(null);

    setUploadStages(
      DEFAULT_STAGE_PIPELINE.map((stage) =>
        stage.stage === 'received'
          ? {
              ...stage,
              state: 'active',
              detail: `Uploading ${file.name}...`,
            }
          : {
              ...stage,
              state: 'pending',
              detail: 'Waiting...',
            }
      )
    );

    setUploading(true);

    try {
      const activeSess = await ensureActiveSession();
      const form = new FormData();

      form.append('image', file);
      form.append('source', 'upload');

      if (forceConfirm) {
        form.append('forceConfirm', 'true');
        if (allowSevereOverride) {
          form.append('allowSevereOverride', 'true');
        }
      }

      if (applyEnhancement) {
        form.append('applyEnhancement', 'true');
      }

      form.append('skipDuplicateCheck', 'true');

      const res = await apiFetch(
        `/api/sessions/${activeSess.id}/sections/inspect-stream`,
        {
          method: 'POST',
          body: form,
        }
      );

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));

        throw new Error(
          errData.error ||
            errData.message ||
            'Image inspection failed.'
        );
      }

      if (!res.body) {
        throw new Error(
          'Streaming inspection response unavailable.'
        );
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      const dispatchSseBlock = (block: string) => {
        const lines = block.split(/\r?\n/);
        let eventName = 'message';
        const dataLines: string[] = [];

        for (const line of lines) {
          if (line.startsWith('event:')) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith('data:')) {
            dataLines.push(line.slice(5).trim());
          }
        }

        if (dataLines.length === 0) {
          return;
        }

        const payload = JSON.parse(dataLines.join('\n'));

        if (eventName === 'stage') {
          applyStageEvent(payload as InspectionStageEvent);
        } else if (eventName === 'quality_warning') {
          if (Array.isArray(payload.stageTrace)) {
            for (const stage of payload.stageTrace as InspectionStageEvent[]) {
              applyStageEvent(stage);
            }
          }

          setSevereOverrideAck(false);

          setPendingWarningUpload({
            file,
            reasons: payload.reasons || ['Image quality warning'],
            qualityMetrics: payload.qualityMetrics,
            previewDataUrl: payload.previewDataUrl || null,
            message:
              payload.message ||
              'Image quality issues detected. Review guidance before proceeding.',
          });
        } else if (eventName === 'duplicate') {
          throw new Error(
            payload.message || 'Duplicate section prevented.'
          );
        } else if (eventName === 'completed') {
          if (Array.isArray(payload.stageTrace)) {
            for (const stage of payload.stageTrace as InspectionStageEvent[]) {
              applyStageEvent(stage);
            }
          }

          setPendingWarningUpload(null);
          setSevereOverrideAck(false);

          const sec = payload.section as SectionRecord;

          setLastInspectedSection(sec);

          setPreviewVariant(
            sec.annotatedImageUrl
              ? 'localized'
              : sec.enhancedImageUrl
                ? 'enhanced'
                : 'original'
          );

          onSessionUpdated(payload.session as InspectionSession);

          const enhNote = sec.enhancementApplied
            ? ' · Illumination normalized separately (original preserved)'
            : '';

          setCaptureBanner(
            `Uploaded image inspected as Section #${sec.sectionIndex} (${sec.status}${enhNote}).`
          );

          if (autoVisualMarkup) {
            void runVisualInspectForSection(activeSess.id, sec);
          }
        } else if (eventName === 'error') {
          throw new Error(
            payload.error || 'Server inspection failed.'
          );
        }
      };

      while (true) {
        const { value, done } = await reader.read();

        if (done) {
          break;
        }

        buffer += decoder.decode(value, {
          stream: true,
        });

        const parts = buffer.split(/\r?\n\r?\n/);
        buffer = parts.pop() || '';

        for (const part of parts) {
          if (part.trim()) {
            dispatchSseBlock(part);
          }
        }
      }

      // Flush any bytes still held by the streaming decoder.
      // Without this, the final partial event can be lost.
      buffer += decoder.decode();

      // Process all complete events remaining in the final buffer.
      const finalParts = buffer.split(/\r?\n\r?\n/);

      for (const part of finalParts) {
        if (part.trim()) {
          dispatchSseBlock(part);
        }
      }
    } catch (err) {
      setUploadError(
        err instanceof Error ? err.message : 'Upload failed.'
      );
    } finally {
      setUploading(false);
    }
  };

  const handleMultiFileUpload = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (files.length === 0) return;
    if (files.length === 1) {
      await handleFileUpload(files[0], false, false, false);
      return;
    }

    setUploadError(null);
    setBatchQualityRejections([]);
    setPendingWarningUpload(null);
    setLastInspectedSection(null);
    setUploading(true);

    let completed = 0;
    const errors: string[] = [];
    const qualityFailures: RejectedBatchImage[] = [];

    try {
      const activeSess = await ensureActiveSession();
      for (let i = 0; i < files.length; i++) {
        const file = files[i];
        const ext = file.name.toLowerCase();
        if (
          !['image/jpeg', 'image/png', 'image/jpg'].includes(file.type) &&
          !ext.endsWith('.jpg') &&
          !ext.endsWith('.jpeg') &&
          !ext.endsWith('.png')
        ) {
          errors.push(`${file.name}: unsupported format`);
          continue;
        }
        if (file.size > 15 * 1024 * 1024) {
          errors.push(`${file.name}: exceeds 15 MB limit`);
          continue;
        }

        setBatchProgress({
          current: i + 1,
          total: files.length,
          currentName: file.name,
        });
        setActiveUploadFilename(file.name);
        const nextUrl = URL.createObjectURL(file);
        setActiveUploadPreviewUrl((prev) => {
          if (prev) URL.revokeObjectURL(prev);
          return nextUrl;
        });

        const form = new FormData();
        form.append('image', file);
        form.append('source', 'upload');
        // Allow analyzable minor lighting warnings with warning metadata,
        // while keeping the server's severe quality gate strictly active.
        form.append('forceConfirm', 'true');
        form.append('skipDuplicateCheck', 'true');

        const res = await apiFetch(`/api/sessions/${activeSess.id}/sections`, {
          method: 'POST',
          body: form,
        });
        const data = await res.json().catch(() => ({}));
        if (res.status === 422 && data.status === 'Poor Image Quality') {
          const reasons = Array.isArray(data.reasons)
            ? (data.reasons as string[])
            : [data.message || 'Unacceptable image quality for defect inspection.'];
          qualityFailures.push({
            name: file.name,
            file,
            reasons,
            message: data.message || 'Capture or upload a clearer photo.',
            qualityMetrics: (data.qualityMetrics as QualityMetrics) ?? null,
            previewDataUrl: typeof data.previewDataUrl === 'string' ? data.previewDataUrl : null,
          });
          setRejectionLog((prev) => [
            `${new Date().toLocaleTimeString()} · ${file.name} rejected (Poor Image Quality): ${reasons.join(' ')}`,
            ...prev.slice(0, 6),
          ]);
          continue;
        }
        if (!res.ok || !data.section || !data.session) {
          errors.push(`${file.name}: ${data.error || data.message || 'inspection failed'}`);
          continue;
        }
        const sec = data.section as SectionRecord;
        setLastInspectedSection(sec);
        setPreviewVariant(
          sec.annotatedImageUrl
            ? 'localized'
            : sec.enhancedImageUrl
              ? 'enhanced'
              : 'original'
        );
        onSessionUpdated(data.session as InspectionSession);
        if (autoVisualMarkup) {
          await runVisualInspectForSection(activeSess.id, sec);
        }
        completed++;
      }

      if (qualityFailures.length > 0) {
        setBatchQualityRejections(qualityFailures);
      }

      setCaptureBanner(
        qualityFailures.length > 0
          ? `Batch inspection finished: ${completed} of ${files.length} image(s) analyzed; ${qualityFailures.length} rejected at the Quality Gate.`
          : `Batch inspection finished: ${completed} of ${files.length} image(s) analyzed in this session.`
      );
      if (errors.length > 0) {
        setUploadError(`Some files were skipped: ${errors.join('; ')}`);
      }
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Batch upload failed.');
    } finally {
      setBatchProgress(null);
      setUploading(false);
    }
  };

  const handleOverrideBatchRejections = async () => {
    if (batchQualityRejections.length === 0) return;
    const targets = [...batchQualityRejections];
    setUploading(true);
    setUploadError(null);
    let completed = 0;
    const errors: string[] = [];

    try {
      const activeSess = await ensureActiveSession();
      for (let i = 0; i < targets.length; i++) {
        const item = targets[i];
        setBatchProgress({
          current: i + 1,
          total: targets.length,
          currentName: item.name,
        });
        const form = new FormData();
        form.append('image', item.file);
        form.append('source', 'upload');
        form.append('forceConfirm', 'true');
        form.append('allowSevereOverride', 'true');
        form.append('skipDuplicateCheck', 'true');

        const res = await apiFetch(`/api/sessions/${activeSess.id}/sections`, {
          method: 'POST',
          body: form,
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok || !data.section || !data.session) {
          errors.push(`${item.name}: ${data.error || data.message || 'override inspection failed'}`);
          continue;
        }
        const sec = data.section as SectionRecord;
        setLastInspectedSection(sec);
        setPreviewVariant(
          sec.annotatedImageUrl
            ? 'localized'
            : sec.enhancedImageUrl
              ? 'enhanced'
              : 'original'
        );
        onSessionUpdated(data.session as InspectionSession);
        if (autoVisualMarkup) {
          await runVisualInspectForSection(activeSess.id, sec);
        }
        completed++;
      }
      setBatchQualityRejections([]);
      setCaptureBanner(
        `Analyzed ${completed} image(s) with severe quality warnings recorded.`
      );
      if (errors.length > 0) {
        setUploadError(`Some files failed: ${errors.join('; ')}`);
      }
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Override inspection failed.');
    } finally {
      setBatchProgress(null);
      setUploading(false);
    }
  };

  const handleVideoUpload = async (file: File) => {
    setVideoError(null);
    setVideoQualityRejections([]);
    setLastInspectedSection(null);
    const ext = file.name.toLowerCase();
    const isVideoType =
      file.type.startsWith('video/') ||
      ['.mp4', '.webm', '.mov', '.m4v', '.ogg'].some((suffix) => ext.endsWith(suffix));
    if (!isVideoType) {
      setVideoError('Unsupported video format. Please upload an MP4, WebM, MOV, or OGG video.');
      return;
    }
    if (file.size > 150 * 1024 * 1024) {
      setVideoError('Video file exceeds 150 MB limit.');
      return;
    }

    const nextVideoUrl = URL.createObjectURL(file);
    setVideoPreviewUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return nextVideoUrl;
    });
    setVideoFilename(file.name);
    setVideoProcessing(true);
    setVideoProgress('Loading video metadata...');

    const extractedUrls: string[] = [];
    try {
      const frames = await extractVideoFrames(file, {
        maxFrames: 8,
        duplicateHammingThreshold: 4,
        onProgress: (msg) => setVideoProgress(msg),
      });
      for (const f of frames) extractedUrls.push(f.previewUrl);

      const activeSess = await ensureActiveSession();
      let analyzedCount = 0;
      const rejectedFrames: RejectedVideoFrame[] = [];

      for (let i = 0; i < frames.length; i++) {
        const frame = frames[i];
        const frameFilename = `${file.name}_t${frame.timestampSec.toFixed(1)}s.jpg`;
        setVideoProgress(
          `Scanning frame ${i + 1} of ${frames.length} (${frame.timestampSec.toFixed(1)}s)...`
        );
        const form = new FormData();
        form.append('image', frame.blob, frameFilename);
        form.append('source', 'upload');
        // Enforce severe quality gate on extracted frames so blurry/dark frames
        // are flagged rather than silently treated as normal quality.
        form.append('forceConfirm', 'true');
        form.append('skipDuplicateCheck', 'true');

        const res = await apiFetch(`/api/sessions/${activeSess.id}/sections`, {
          method: 'POST',
          body: form,
        });
        const data = await res.json().catch(() => ({}));
        if (res.status === 422 && data.status === 'Poor Image Quality') {
          const reasons = Array.isArray(data.reasons)
            ? (data.reasons as string[])
            : [data.message || 'Unacceptable frame quality.'];
          const qm = (data.qualityMetrics as QualityMetrics) ?? null;
          const qualityScore =
            (qm?.lightingUniformity ?? 0) * 100 +
            Math.min(qm?.sharpness ?? 0, 200) * 0.25;
          rejectedFrames.push({
            label: `Frame at ${frame.timestampSec.toFixed(1)}s`,
            timestampSec: frame.timestampSec,
            filename: frameFilename,
            blob: frame.blob,
            reasons,
            qualityMetrics: qm,
            previewDataUrl: typeof data.previewDataUrl === 'string' ? data.previewDataUrl : null,
            qualityScore,
          });
          continue;
        }
        if (res.ok && data.session && data.section) {
          const sec = data.section as SectionRecord;
          onSessionUpdated(data.session as InspectionSession);
          setLastInspectedSection(sec);
          if (autoVisualMarkup) {
            await runVisualInspectForSection(activeSess.id, sec);
          }
          analyzedCount++;
        }
      }

      if (rejectedFrames.length > 0) {
        setVideoQualityRejections(rejectedFrames);
      }

      if (analyzedCount === 0) {
        if (rejectedFrames.length > 0) {
          setVideoProgress(null);
          setVideoError(
            'All sampled video frames failed strict lighting/quality checks. Review the best frame and cloth color below, or click "Inspect Best Frame Anyway" to run material and defect detection with quality warnings recorded.'
          );
          return;
        }
        throw new Error('Video frames could not be analyzed by the inspection server.');
      }

      setVideoProgress(
        rejectedFrames.length > 0
          ? `Completed: ${analyzedCount} frame(s) analyzed; ${rejectedFrames.length} skipped due to poor image quality.`
          : `Completed: ${analyzedCount} distinct video frame(s) analyzed from ${file.name}.`
      );
      setCaptureBanner(
        `Video inspection complete: ${analyzedCount} frame(s) from ${file.name} analyzed and summarized below.`
      );
    } catch (err) {
      setVideoError(err instanceof Error ? err.message : 'Video inspection failed.');
      setVideoProgress(null);
    } finally {
      for (const u of extractedUrls) URL.revokeObjectURL(u);
      setVideoProcessing(false);
    }
  };

  const handleOverrideVideoFrames = async (selection: 'best' | 'all') => {
    if (videoQualityRejections.length === 0) return;
    const sorted = [...videoQualityRejections].sort((a, b) => b.qualityScore - a.qualityScore);
    const targets = selection === 'best' ? [sorted[0]] : videoQualityRejections;

    setVideoProcessing(true);
    setVideoError(null);
    let analyzedCount = 0;

    try {
      const activeSess = await ensureActiveSession();
      for (let i = 0; i < targets.length; i++) {
        const item = targets[i];
        setVideoProgress(
          `Running inspection with quality warning on ${item.label} (${i + 1}/${targets.length})...`
        );
        const form = new FormData();
        form.append('image', item.blob, item.filename);
        form.append('source', 'upload');
        form.append('forceConfirm', 'true');
        form.append('allowSevereOverride', 'true');
        form.append('skipDuplicateCheck', 'true');

        const res = await apiFetch(`/api/sessions/${activeSess.id}/sections`, {
          method: 'POST',
          body: form,
        });
        const data = await res.json().catch(() => ({}));
        if (res.ok && data.session && data.section) {
          const sec = data.section as SectionRecord;
          onSessionUpdated(data.session as InspectionSession);
          setLastInspectedSection(sec);
          if (autoVisualMarkup) {
            await runVisualInspectForSection(activeSess.id, sec);
          }
          analyzedCount++;
        }
      }

      if (analyzedCount === 0) {
        throw new Error('Could not complete override inspection on the selected video frame(s).');
      }

      if (selection === 'all') {
        setVideoQualityRejections([]);
      } else {
        setVideoQualityRejections((prev) => prev.filter((item) => item.label !== targets[0].label));
      }

      setVideoProgress(
        `Analyzed ${analyzedCount} video frame(s) with severe quality warnings recorded.`
      );
      setCaptureBanner(
        `Analyzed ${analyzedCount} video frame(s) under quality override — review quality warnings alongside results.`
      );
    } catch (err) {
      setVideoError(err instanceof Error ? err.message : 'Video override inspection failed.');
      setVideoProgress(null);
    } finally {
      setVideoProcessing(false);
    }
  };

  const handleDeleteSection = async (sectionId: string) => {
    if (!session) return;

    try {
      const res = await apiFetch(
        `/api/sessions/${session.id}/sections/${sectionId}`,
        {
          method: 'DELETE',
        }
      );

      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));

        throw new Error(
          errorData.message ||
            errorData.error ||
            `Failed to delete section (HTTP ${res.status}).`
        );
      }

      const updated = (await res.json()) as InspectionSession;
      onSessionUpdated(updated);
      setLastInspectedSection((prev) => (prev?.id === sectionId ? null : prev));
      setLastCameraSection((prev) => (prev?.id === sectionId ? null : prev));
      setCaptureBanner('Section deleted successfully.');
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : 'Failed to delete section.';

      setRejectionLog((prev) => [
        `${new Date().toLocaleTimeString()} · ${message}`,
        ...prev.slice(0, 6),
      ]);
    }
  };

  const handleAnalyzeAll = async () => {
    if (!session || session.sections.length === 0) {
      return;
    }

    setIsAnalyzingAll(true);

    try {
      const res = await apiFetch(
        `/api/sessions/${session.id}/analyze-all`,
        {
          method: 'POST',
        }
      );

      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));

        throw new Error(
          errorData.message ||
            errorData.error ||
            `Failed to analyze sections (HTTP ${res.status}).`
        );
      }

      const updated = (await res.json()) as InspectionSession;

      onSessionUpdated(updated);

      setCaptureBanner(
        `Analyzed all ${updated.sections.length} section(s).`
      );
    } catch (err) {
      setCaptureBanner(
        err instanceof Error
          ? err.message
          : 'Failed to analyze sections.'
      );
    } finally {
      setIsAnalyzingAll(false);
    }
  };

  const roiBorderClass =
    liveMetrics?.roiStatus === 'ready'
      ? 'border-emerald-500 shadow-[0_0_0_9999px_rgba(15,23,42,0.38)]'
      : liveMetrics?.roiStatus === 'unacceptable'
        ? 'border-red-500 shadow-[0_0_0_9999px_rgba(15,23,42,0.45)]'
        : 'border-amber-400 shadow-[0_0_0_9999px_rgba(15,23,42,0.40)]';

  const guidanceBgClass =
    liveMetrics?.roiStatus === 'ready'
      ? 'bg-emerald-950/90 text-emerald-100 border-emerald-500/60'
      : liveMetrics?.roiStatus === 'unacceptable'
        ? 'bg-red-950/90 text-red-100 border-red-500/60'
        : 'bg-slate-900/90 text-amber-100 border-amber-400/60';

  return (
    <div className="space-y-6">
      {/* Header Toolbar */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-200 pb-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900">
            Fabric Inspection Console
          </h1>
          <p className="text-xs text-slate-500 mt-1 font-mono">
            {session
              ? `Active Session: ${session.id} · ${session.sections.length} Section(s)`
              : 'No active session yet — will auto-create on first capture or upload'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {/* Mode Switcher */}
          <div className="inline-flex p-1 bg-slate-200/75 rounded-lg">
            <button
              onClick={() => setMode('webcam')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                mode === 'webcam'
                  ? 'bg-white text-slate-900 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Webcam Inspection
            </button>

            <button
              onClick={() => {
                stopCamera();
                setMode('upload');
              }}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                mode === 'upload'
                  ? 'bg-white text-slate-900 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Image Upload
            </button>

            <button
              onClick={() => {
                stopCamera();
                setMode('video');
              }}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                mode === 'video'
                  ? 'bg-white text-slate-900 shadow-sm'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Video Upload
            </button>
          </div>

          {session && session.sections.length > 0 && (
            <button
              onClick={onViewResults}
              className="px-3.5 py-2 text-xs font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors whitespace-nowrap"
            >
              View Results & Report ({session.sections.length})
            </button>
          )}
        </div>
      </div>

      {captureBanner && (
        <div className="flex items-center justify-between gap-3 px-4 py-2.5 bg-blue-50 border border-blue-200 rounded-lg text-xs text-blue-900">
          <span>{captureBanner}</span>
          <button
            onClick={() => setCaptureBanner(null)}
            className="text-blue-700 hover:text-blue-900 font-medium"
          >
            Dismiss
          </button>
        </div>
      )}

      {mode === 'webcam' ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Primary Camera Viewport (8 cols) */}
          <div className="lg:col-span-8 space-y-4">
            {/* Camera Controls Bar */}
            <div className="bg-white border border-slate-200 rounded-lg p-3 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                {cameraState !== 'active' ? (
                  <button
                    onClick={() => void startCamera()}
                    disabled={cameraState === 'starting'}
                    className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 disabled:opacity-60 transition-colors whitespace-nowrap"
                  >
                    {cameraState === 'starting' ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Camera className="w-3.5 h-3.5" />
                    )}
                    {cameraState === 'starting'
                      ? 'Starting Camera...'
                      : 'Start Camera'}
                  </button>
                ) : (
                  <>
                    <button
                      onClick={stopCamera}
                      className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 rounded-lg hover:bg-slate-200 transition-colors whitespace-nowrap"
                    >
                      <CameraOff className="w-3.5 h-3.5" />
                      Stop
                    </button>

                    <button
                      onClick={() => void startCamera()}
                      className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 rounded-lg hover:bg-slate-200 transition-colors whitespace-nowrap"
                    >
                      <RefreshCw className="w-3.5 h-3.5" />
                      Restart
                    </button>
                  </>
                )}

                {devices.length > 0 && (
                  <select
                    aria-label="Select camera device"
                    value={selectedDeviceId}
                    onChange={(e) => {
                      const nextId = e.target.value;
                      setSelectedDeviceId(nextId);

                      if (cameraState === 'active') {
                        void startCamera(nextId);
                      }
                    }}
                    className="px-2.5 py-2 text-xs bg-white border border-slate-300 rounded-lg text-slate-800 max-w-[220px]"
                  >
                    {devices.map((device, idx) => (
                      <option
                        key={device.deviceId || idx}
                        value={device.deviceId}
                      >
                        {device.label || `Camera ${idx + 1}`}
                      </option>
                    ))}
                  </select>
                )}
              </div>

              <div className="flex items-center gap-2">
                <button
                  onClick={() =>
                    void onUpdateSettings({
                      voiceGuidanceEnabled: !settings.voiceGuidanceEnabled,
                    })
                  }
                  disabled={!speechSupported}
                  title={
                    speechSupported
                      ? 'Toggle spoken assistant guidance'
                      : 'Browser speech synthesis unavailable'
                  }
                  className={`inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap ${
                    settings.voiceGuidanceEnabled && speechSupported
                      ? 'bg-slate-900 text-white border-slate-900'
                      : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                  } disabled:opacity-50`}
                >
                  {settings.voiceGuidanceEnabled && speechSupported ? (
                    <Volume2 className="w-3.5 h-3.5" />
                  ) : (
                    <VolumeX className="w-3.5 h-3.5" />
                  )}

                  {speechSupported
                    ? settings.voiceGuidanceEnabled
                      ? 'Voice On'
                      : 'Voice Off'
                    : 'Voice Unavailable'}
                </button>

                <button
                  onClick={() =>
                    void onUpdateSettings({
                      autoCaptureEnabled: !settings.autoCaptureEnabled,
                    })
                  }
                  className={`px-3 py-2 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap ${
                    settings.autoCaptureEnabled
                      ? 'bg-emerald-50 text-emerald-800 border-emerald-300'
                      : 'bg-white text-slate-700 border-slate-300'
                  }`}
                >
                  Auto-Capture: {settings.autoCaptureEnabled ? 'On' : 'Off'}
                </button>
              </div>
            </div>

            {/* Live Video Feed + ROI Overlay */}
            <div className="relative bg-slate-950 border border-slate-800 rounded-lg overflow-hidden aspect-video flex items-center justify-center">
              <video
                ref={videoRef}
                playsInline
                muted
                className={`w-full h-full object-cover ${
                  cameraState === 'active' ? 'block' : 'hidden'
                }`}
              />

              {cameraState === 'idle' && (
                <div className="text-center px-6 py-12 space-y-3">
                  <Camera className="w-10 h-10 text-slate-500 mx-auto" />
                  <p className="text-sm font-medium text-slate-200">
                    Camera Preview Ready
                  </p>
                  <p className="text-xs text-slate-400 max-w-md mx-auto">
                    Click Start Camera to activate real-time fabric positioning
                    guidance, image-quality scoring, and automatic section
                    capture.
                  </p>
                </div>
              )}

              {cameraState === 'error' && (
                <div className="text-center px-6 py-12 space-y-3 max-w-md">
                  <AlertTriangle className="w-10 h-10 text-red-400 mx-auto" />
                  <p className="text-sm font-medium text-red-200">
                    Camera Unavailable
                  </p>
                  <p className="text-xs text-slate-300">{cameraError}</p>

                  <div className="flex items-center justify-center gap-3 pt-2">
                    <button
                      onClick={() => void startCamera()}
                      className="px-3.5 py-2 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700"
                    >
                      Retry Camera
                    </button>

                    <button
                      onClick={() => setMode('upload')}
                      className="px-3.5 py-2 text-xs font-medium text-slate-200 bg-slate-800 rounded-lg hover:bg-slate-700"
                    >
                      Switch to Upload
                    </button>
                  </div>
                </div>
              )}

              {/* Stable ROI Inspection Region */}
              {cameraState === 'active' && (
                <>
                  <div
                    style={{
                      left: `${DEFAULT_ROI_BOX.x * 100}%`,
                      top: `${DEFAULT_ROI_BOX.y * 100}%`,
                      width: `${DEFAULT_ROI_BOX.width * 100}%`,
                      height: `${DEFAULT_ROI_BOX.height * 100}%`,
                    }}
                    className={`absolute border-2 rounded-md pointer-events-none transition-colors duration-200 ${roiBorderClass}`}
                  >
                    <div className="absolute -top-6 left-0 px-2 py-0.5 rounded bg-slate-950/85 text-[11px] font-mono text-white whitespace-nowrap">
                      ROI ·{' '}
                      {liveMetrics?.roiStatus === 'ready'
                        ? 'ACCEPTABLE (GREEN)'
                        : liveMetrics?.roiStatus === 'unacceptable'
                          ? 'REPOSITION / QUALITY ISSUE (RED)'
                          : 'ADJUSTING (AMBER)'}
                    </div>
                  </div>

                  {captureFlash && (
                    <div
                      aria-hidden="true"
                      className="animate-capture-flash pointer-events-none absolute inset-0 bg-white/80 z-10"
                    />
                  )}

                  {/* Top-Right Resolution & Init Timing */}
                  <div className="absolute top-3 right-3 px-2.5 py-1 rounded bg-slate-950/80 text-[11px] font-mono tabular-nums text-slate-200">
                    {liveMetrics
                      ? `${liveMetrics.resolution.width}×${liveMetrics.resolution.height}`
                      : 'Initializing...'}
                    {cameraInitMs !== null
                      ? ` · Init ${cameraInitMs}ms`
                      : ''}
                  </div>

                  {/* Bottom Intelligent Guidance Scrim */}
                  {liveMetrics && (
                    <div
                      className={`absolute bottom-3 left-3 right-3 px-4 py-2.5 rounded-lg border backdrop-blur-sm flex items-center justify-between gap-4 ${guidanceBgClass}`}
                    >
                      <div className="min-w-0">
                        <div className="text-sm font-medium truncate">
                          {liveMetrics.guidanceMessage}
                        </div>

                        <div className="text-[11px] font-mono opacity-85 mt-0.5">
                          Condition: {liveMetrics.imageCondition}
                          {retakeTargetId
                            ? ' · Retaking selected section'
                            : ''}
                        </div>
                      </div>

                      {settings.autoCaptureEnabled && (
                        <div className="w-28 shrink-0">
                          <div className="flex justify-between text-[10px] font-mono mb-1">
                            <span>Hold Steady</span>
                            <span className="tabular-nums">
                              {readyProgress}%
                            </span>
                          </div>

                          <div className="h-1.5 bg-black/40 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-emerald-400 transition-all duration-100"
                              style={{ width: `${readyProgress}%` }}
                            />
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </>
              )}
            </div>

            {/* Capture Action Row */}
            <div className="flex flex-wrap items-center justify-between gap-3 bg-white border border-slate-200 rounded-lg p-3">
              <div className="flex items-center gap-2">
                <button
                  onClick={() => void captureCurrentRoi(true)}
                  disabled={cameraState !== 'active'}
                  className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800 disabled:opacity-40 transition-colors whitespace-nowrap"
                >
                  <Camera className="w-3.5 h-3.5" />
                  {retakeTargetId
                    ? 'Capture Retake Section'
                    : 'Manual Capture Section'}
                </button>

                {retakeTargetId && (
                  <button
                    onClick={() => setRetakeTargetId(null)}
                    className="px-3 py-2 text-xs font-medium text-slate-600 hover:text-slate-900"
                  >
                    Cancel Retake
                  </button>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  onClick={() => liveMultiFileInputRef.current?.click()}
                  disabled={uploading}
                  className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-blue-700 bg-blue-50 border border-blue-200 rounded-lg hover:bg-blue-100 disabled:opacity-40 whitespace-nowrap"
                >
                  <Images className="w-3.5 h-3.5" />
                  Add Images to Session
                </button>
                <input
                  ref={liveMultiFileInputRef}
                  type="file"
                  multiple
                  accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                  disabled={uploading}
                  onChange={(e) => {
                    if (e.target.files && e.target.files.length > 0) {
                      void handleMultiFileUpload(e.target.files);
                    }
                    e.target.value = '';
                  }}
                  className="hidden"
                />

                <button
                  type="button"
                  onClick={() => setAutoCameraVisualMarkup((value) => !value)}
                  aria-pressed={autoCameraVisualMarkup}
                  className={`px-3 py-2 text-xs font-semibold rounded-lg border whitespace-nowrap ${
                    autoCameraVisualMarkup
                      ? 'bg-cyan-50 text-cyan-800 border-cyan-300'
                      : 'bg-white text-slate-600 border-slate-300'
                  }`}
                >
                  Circle Defects: {autoCameraVisualMarkup ? 'ON' : 'OFF'}
                </button>

                <button
                  onClick={() => void handleCalibrateToCamera()}
                  disabled={!liveMetrics}
                  className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 border border-slate-300 rounded-lg hover:bg-slate-50 disabled:opacity-40 whitespace-nowrap"
                >
                  <Sliders className="w-3.5 h-3.5" />
                  Calibrate to Camera
                </button>

                {(processingQueueCount > 0 || uploading) && (
                  <span className="inline-flex items-center gap-1.5 text-xs font-mono text-blue-700">
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    {batchProgress
                      ? `Image ${batchProgress.current}/${batchProgress.total}`
                      : `Processing (${processingQueueCount})`}
                  </span>
                )}
              </div>
            </div>

            {cameraCapturePreviewUrl && cameraScanning && (
              <div className="bg-white border border-cyan-200 rounded-lg p-4 space-y-2">
                <div className="flex items-center gap-2 text-sm font-semibold text-cyan-800">
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Camera capture ? ONNX inspection in progress
                </div>
                <div className="relative aspect-[4/3] bg-slate-950 rounded-lg overflow-hidden">
                  <img
                    src={cameraCapturePreviewUrl}
                    alt="Captured webcam frame being inspected"
                    className="w-full h-full object-contain"
                  />
                  <div className="pointer-events-none absolute inset-0 overflow-hidden">
                    <div className="absolute inset-x-0 top-0 h-1 bg-cyan-300 shadow-[0_0_18px_5px_rgba(34,211,238,0.75)] animate-loom-scan" />
                  </div>
                </div>
              </div>
            )}

            {/* Live Camera Latest Detection Card */}
            {lastCameraSection && (
              <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2.5">
                  <div>
                    <div className="text-sm font-semibold text-slate-900">
                      Latest Live Scan — Section #{lastCameraSection.sectionIndex}
                    </div>
                    <div className="text-[11px] font-mono text-slate-500">
                      {lastCameraSection.qualityMetrics.imageCondition} · {lastCameraSection.timings.totalMs} ms
                    </div>
                  </div>
                  <StatusLabel
                    status={lastCameraSection.status}
                    defectBoxCount={lastCameraSection.defectBoxes.length}
                  />
                </div>

                <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-start">
                  <div className="md:col-span-6 space-y-2">
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                      {lastCameraSection.visualInspection?.annotatedImageUrl && (
                        <button
                          onClick={() => setCameraPreviewVariant('visual')}
                          className={`px-2.5 py-1 rounded border font-medium ${
                            cameraPreviewVariant === 'visual'
                              ? 'bg-slate-900 text-white border-slate-900'
                              : 'bg-white text-slate-700 border-slate-300'
                          }`}
                        >
                          Visual AI Markup
                        </button>
                      )}
                      {lastCameraSection.annotatedImageUrl && (
                        <button
                          onClick={() => setCameraPreviewVariant('localized')}
                          className={`px-2.5 py-1 rounded border font-medium ${
                            cameraPreviewVariant === 'localized'
                              ? 'bg-slate-900 text-white border-slate-900'
                              : 'bg-white text-slate-700 border-slate-300'
                          }`}
                        >
                          Marked Defects
                        </button>
                      )}
                      <button
                        onClick={() => setCameraPreviewVariant('original')}
                        className={`px-2.5 py-1 rounded border font-medium ${
                          cameraPreviewVariant === 'original'
                            ? 'bg-slate-900 text-white border-slate-900'
                            : 'bg-white text-slate-700 border-slate-300'
                        }`}
                      >
                        Original Capture (unchanged)
                      </button>
                      {lastCameraSection.visualInspection?.annotatedImageUrl && (
                        <a
                          href={lastCameraSection.visualInspection.annotatedImageUrl}
                          download={`${session?.id || 'inspection'}-section-${lastCameraSection.sectionIndex}-visual-ai.png`}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-cyan-200 bg-cyan-50 text-cyan-800 font-medium hover:bg-cyan-100"
                        >
                          <Download className="w-3 h-3" />
                          Download Visual AI photo
                        </a>
                      )}
                      {lastCameraSection.annotatedImageUrl && (
                        <a
                          href={lastCameraSection.annotatedImageUrl}
                          download={`${session?.id || 'inspection'}-section-${lastCameraSection.sectionIndex}-annotated.png`}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-blue-200 bg-blue-50 text-blue-800 font-medium hover:bg-blue-100"
                        >
                          <Download className="w-3 h-3" />
                          Download annotated photo
                        </a>
                      )}
                    </div>

                    <div className="aspect-[4/3] bg-slate-950 rounded-lg overflow-hidden border border-slate-200">
                      <img
                        src={
                          cameraPreviewVariant === 'visual' &&
                          lastCameraSection.visualInspection?.annotatedImageUrl
                            ? lastCameraSection.visualInspection.annotatedImageUrl
                            : cameraPreviewVariant === 'localized' &&
                                lastCameraSection.annotatedImageUrl
                              ? lastCameraSection.annotatedImageUrl
                              : lastCameraSection.originalImageUrl
                        }
                        alt={`Live scan section ${lastCameraSection.sectionIndex}`}
                        className="w-full h-full object-contain"
                      />
                    </div>
                  </div>

                  <div className="md:col-span-6 space-y-3 text-xs">
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          const id = cameraSessionId || session?.id;
                          if (id) {
                            void runVisualInspectForSection(id, lastCameraSection, 'camera');
                          }
                        }}
                        disabled={cameraVisualInspecting || !(cameraSessionId || session?.id)}
                        className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-cyan-700 text-white text-xs font-semibold hover:bg-cyan-800 disabled:opacity-40"
                      >
                        {cameraVisualInspecting
                          ? <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          : <RefreshCw className="w-3.5 h-3.5" />}
                        {lastCameraSection.visualInspection
                          ? 'Re-run Visual Markup'
                          : 'Mark Defects on Photo'}
                      </button>
                      {cameraVisualInspecting && (
                        <span className="text-cyan-800 text-xs">Visual AI is marking the captured photo?</span>
                      )}
                    </div>

                    {cameraVisualInspectError && (
                      <div className="p-2.5 rounded border border-red-200 bg-red-50 text-red-800">
                        Visual AI markup failed: {cameraVisualInspectError}
                      </div>
                    )}

                    {lastCameraSection.visualInspection && (
                      <div className="p-2.5 rounded border border-cyan-200 bg-cyan-50/60 space-y-2">
                        <div className="font-semibold text-cyan-950">
                          Visual AI Findings ({lastCameraSection.visualInspection.findings.length})
                        </div>
                        {lastCameraSection.visualInspection.findings.length > 0 ? (
                          <div className="flex flex-wrap gap-1.5">
                            {lastCameraSection.visualInspection.findings.map((finding) => (
                              <span
                                key={`${finding.regionNumber}-${finding.label}`}
                                className="px-2 py-1 rounded bg-white border border-cyan-200 text-cyan-900"
                              >
                                {finding.displayName} ? {(finding.confidence * 100).toFixed(1)}%
                              </span>
                            ))}
                          </div>
                        ) : (
                          <div className="text-cyan-900">
                            {lastCameraSection.visualInspection.summary || 'No Visual AI findings were returned.'}
                          </div>
                        )}
                        {lastCameraSection.visualInspection.summary && (
                          <p className="text-cyan-900">
                            {lastCameraSection.visualInspection.summary}
                          </p>
                        )}
                        {lastCameraSection.visualInspection.modelDiagnosticNote && (
                          <p className="text-[11px] text-slate-600">
                            {lastCameraSection.visualInspection.modelDiagnosticNote}
                          </p>
                        )}
                      </div>
                    )}

                    {lastCameraSection.qualityMetrics.fabricColor && (
                      <div className="p-2.5 rounded bg-slate-50 border border-slate-200 flex items-center justify-between gap-2">
                        <div>
                          <div className="text-[11px] text-slate-500">Estimated Cloth Color</div>
                          <div className="mt-0.5 font-medium text-slate-900">
                            {lastCameraSection.qualityMetrics.fabricColor.name}{' '}
                            <span className="font-mono text-[11px] text-slate-500">
                              ({lastCameraSection.qualityMetrics.fabricColor.hex})
                            </span>
                          </div>
                        </div>
                        <span
                          className="w-6 h-6 rounded border border-slate-300 shrink-0"
                          style={{ backgroundColor: lastCameraSection.qualityMetrics.fabricColor.hex }}
                          title={lastCameraSection.qualityMetrics.fabricColor.lightingNote}
                        />
                      </div>
                    )}

                    <div className="p-2.5 rounded bg-slate-50 border border-slate-200">
                      <div className="text-[11px] text-slate-500">Material Classification</div>
                      <div className="mt-0.5 font-medium text-slate-900">
                        {formatExperimentalMaterialPrediction(
                          lastCameraSection.materialPrediction,
                          lastCameraSection.materialConfidence,
                          lastCameraSection.materialProbabilities
                        )}
                      </div>
                    </div>

                    <div className="p-2.5 rounded bg-amber-50/60 border border-amber-200 space-y-1.5">
                      <div className="text-[11px] font-medium text-amber-950">
                        Defect Classifier (not localization)
                      </div>
                      {lastCameraSection.defectCategory && (
                        <div className="text-amber-950">
                          Top class: {formatDefectDisplayName(lastCameraSection.defectCategory)} ·{' '}
                          {((lastCameraSection.confidence || 0) * 100).toFixed(1)}%
                        </div>
                      )}
                      {getUnlocalizedClassifierMessage(
                        lastCameraSection.defectCategory,
                        lastCameraSection.confidence,
                        lastCameraSection.defectBoxes
                      ) && (
                        <div className="font-medium text-amber-900">
                          {getUnlocalizedClassifierMessage(
                            lastCameraSection.defectCategory,
                            lastCameraSection.confidence,
                            lastCameraSection.defectBoxes
                          )}
                        </div>
                      )}
                      {lastCameraSection.classProbabilities.map((item) => (
                        <div
                          key={item.label}
                          className="flex justify-between gap-3 text-[11px] text-amber-900"
                        >
                          <span>{formatDefectDisplayName(item.label)}</span>
                          <span className="font-mono tabular-nums">
                            {(item.probability * 100).toFixed(1)}%
                          </span>
                        </div>
                      ))}
                    </div>

                    <div className="p-2.5 rounded bg-slate-50 border border-slate-200 space-y-1.5">
                      <div className="text-[11px] text-slate-500">
                        Localized Defect Detections ({lastCameraSection.defectBoxes.length})
                      </div>
                      <div className="font-mono text-slate-800">
                        Counts: {countDefectsByLabel(lastCameraSection.defectBoxes, true)
                          .map(({ label, count }) => `${formatDefectDisplayName(label)}: ${count}`)
                          .join(' · ')}
                      </div>
                      {lastCameraSection.defectBoxes.length > 0 ? (
                        <>
                          <div className="space-y-1.5 pt-1">
                            {lastCameraSection.defectBoxes.map((box, idx) => {
                              const m = getDefectBoxGeometryMetrics(
                                box,
                                lastCameraSection.qualityMetrics.resolution
                              );
                              return (
                                <div key={idx} className="font-mono text-[11px] text-slate-700 space-y-0.5 p-2 rounded bg-white border border-slate-200">
                                  <div className="font-semibold text-slate-900">
                                    #{box.regionNumber || idx + 1} · Class: {formatDefectDisplayName(box.label)} ({box.label}) · Confidence: {(box.confidence * 100).toFixed(1)}%
                                  </div>
                                  <div className="text-[10px] text-slate-600">
                                    Top: {m.topPct}%{m.topPx !== null ? ` (${m.topPx}px)` : ''} · Left: {m.leftPct}%{m.leftPx !== null ? ` (${m.leftPx}px)` : ''} · Width: {m.widthPct}%{m.widthPx !== null ? ` (${m.widthPx}px)` : ''} · Height: {m.heightPct}%{m.heightPx !== null ? ` (${m.heightPx}px)` : ''}
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        </>
                      ) : (
                        <div className="text-slate-600">
                          No defect confidently detected. This image is not certified defect-free.
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Right Live Quality Telemetry & Rejection Reasons (4 cols) */}
          <div className="lg:col-span-4 space-y-4">
            <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
              <h2 className="text-sm font-semibold text-slate-900 border-b border-slate-100 pb-2">
                Real-Time Image Quality Metrics
              </h2>

              {!liveMetrics ? (
                <p className="text-xs text-slate-500 py-4">
                  Start the camera to measure brightness, Laplacian sharpness,
                  blur, noise, illumination uniformity, coverage, and motion
                  stability.
                </p>
              ) : (
                <div className="grid grid-cols-2 gap-2.5 text-xs">
                  {[
                    {
                      label: 'Brightness',
                      val: `${liveMetrics.brightness}`,
                      ok:
                        liveMetrics.brightness >= settings.brightnessMin &&
                        liveMetrics.brightness <= settings.brightnessMax,
                    },
                    {
                      label: 'Sharpness (Lap)',
                      val: `${liveMetrics.sharpness}`,
                      ok: liveMetrics.sharpness >= settings.sharpnessMin,
                    },
                    {
                      label: 'Blur Index',
                      val: `${liveMetrics.blurScore}`,
                      ok: liveMetrics.blurScore <= settings.blurMax,
                    },
                    {
                      label: 'Noise (σ)',
                      val: `${liveMetrics.noiseEstimate}`,
                      ok: liveMetrics.noiseEstimate <= settings.noiseMax,
                    },
                    {
                      label: 'Uniformity',
                      val: `${(
                        liveMetrics.lightingUniformity * 100
                      ).toFixed(0)}%`,
                      ok:
                        liveMetrics.lightingUniformity >=
                        settings.uniformityMin,
                    },
                    {
                      label: 'Fabric Coverage',
                      val: `${(
                        liveMetrics.fabricCoverage * 100
                      ).toFixed(0)}%`,
                      ok:
                        liveMetrics.fabricCoverage >= settings.coverageMin,
                    },
                    {
                      label: 'Center Offset',
                      val: `${(
                        liveMetrics.centerOffsetRatio * 100
                      ).toFixed(0)}%`,
                      ok:
                        liveMetrics.centerOffsetRatio <=
                        settings.centerOffsetMax,
                    },
                    {
                      label: 'Motion Delta',
                      val: `${liveMetrics.motionDelta}`,
                      ok: liveMetrics.motionDelta <= settings.motionMax,
                    },
                  ].map((metric) => (
                    <div
                      key={metric.label}
                      className="p-2.5 rounded border border-slate-200 bg-slate-50/70"
                    >
                      <div className="text-[11px] text-slate-500">
                        {metric.label}
                      </div>

                      <div
                        className={`mt-0.5 text-sm font-mono font-semibold tabular-nums ${
                          metric.ok
                            ? 'text-slate-900'
                            : 'text-amber-700'
                        }`}
                      >
                        {metric.val}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Rejection / Assistant Activity Log */}
            <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5">
              <h2 className="text-sm font-semibold text-slate-900">
                Quality Gate & Rejection Log
              </h2>

              {liveMetrics &&
                liveMetrics.rejectionReasons.length > 0 && (
                  <div className="p-2.5 rounded bg-amber-50 border border-amber-200 text-xs text-amber-900 space-y-1">
                    <div className="font-medium">
                      Active Capture Blockers:
                    </div>

                    {liveMetrics.rejectionReasons.map((reason, index) => (
                      <div key={index}>· {reason}</div>
                    ))}
                  </div>
                )}

              {rejectionLog.length === 0 ? (
                <p className="text-xs text-slate-500">
                  No rejected or duplicate captures logged.
                </p>
              ) : (
                <ul className="space-y-1.5 text-[11px] font-mono text-slate-600">
                  {rejectionLog.map((entry, index) => (
                    <li
                      key={index}
                      className="border-b border-slate-100 pb-1 last:border-0"
                    >
                      {entry}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </div>
      ) : mode === 'upload' ? (
        /* Image Upload Inspection Panel */
        <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
          <div className="flex flex-col md:flex-row md:items-start justify-between gap-4">
            <div className="max-w-xl space-y-2">
              <h2 className="text-base font-semibold text-slate-900">
                Upload Fabric Image for Quality & Defect Inspection
              </h2>

              <p className="text-xs text-slate-600">
                Supports JPG, JPEG, and PNG images up to 15 MB. Every uploaded
                image undergoes brightness, sharpness, noise, and illumination
                checks before ONNX classification.
              </p>
            </div>

            <div className="p-3 rounded-lg bg-slate-50 border border-slate-200 text-xs space-y-1.5 min-w-[270px]">
              <div className="flex items-center justify-between gap-3">
                <span className="font-semibold text-slate-900">
                  ONNX Pipeline ({models.filter((model) => model.loaded).length}/
                  {models.length || 3} Active)
                </span>

                <button
                  onClick={onOpenModels}
                  className="text-blue-600 hover:text-blue-800 font-medium whitespace-nowrap"
                >
                  Inspect Models
                </button>
              </div>

              <div className="space-y-0.5 text-[11px] font-mono text-slate-600">
                {models.map((model) => (
                  <div
                    key={model.id}
                    className="flex items-center justify-between gap-2"
                  >
                    <span className="truncate">{model.filename}</span>

                    <span
                      className={
                        model.loaded
                          ? 'text-emerald-700'
                          : 'text-amber-700'
                      }
                    >
                      {model.loaded
                        ? 'Ready'
                        : model.exists
                          ? 'Load Error'
                          : 'Missing'}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          <label className="flex flex-col items-center justify-center border-2 border-dashed border-slate-300 rounded-lg p-8 cursor-pointer hover:border-blue-500 hover:bg-slate-50 transition-colors">
            <Upload className="w-7 h-7 text-slate-400 mb-2.5" />

            <span className="text-sm font-medium text-slate-800">
              {uploading
                ? batchProgress
                  ? `Inspecting Image ${batchProgress.current} of ${batchProgress.total} (${batchProgress.currentName})...`
                  : 'Running Real-Time AI Fabric Inspection...'
                : 'Select 1 or Multiple JPG, JPEG, or PNG Fabric Images'}
            </span>

            <span className="text-xs text-slate-500 mt-1">
              Preserves original upload(s), evaluates quality, runs loaded ONNX
              models, and combines results in one session
            </span>

            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".jpg,.jpeg,.png,image/jpeg,image/png"
              disabled={uploading}
              onChange={(e) => {
                if (e.target.files && e.target.files.length > 0) {
                  void handleMultiFileUpload(e.target.files);
                }

                e.target.value = '';
              }}
              className="hidden"
            />
          </label>

          <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 rounded-lg bg-blue-50/70 border border-blue-200 text-xs">
            <label className="inline-flex items-center gap-2 text-blue-950 cursor-pointer font-medium">
              <input
                type="checkbox"
                checked={autoVisualMarkup}
                onChange={(e) => setAutoVisualMarkup(e.target.checked)}
                className="rounded border-blue-400"
              />
              Auto-run Visual AI Defect Markup (circles &amp; labels Stains, Holes, Broken Threads, and Oil Spots on uploaded images)
            </label>
            {visualInspecting && (
              <span className="inline-flex items-center gap-1.5 text-blue-700 font-mono text-[11px]">
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                Inspecting defects &amp; drawing marks...
              </span>
            )}
          </div>

          {/* Live Image Inspection Stage with Scanning Overlay */}
          {activeUploadPreviewUrl &&
            (uploading || lastInspectedSection) &&
            !pendingWarningUpload && (
              <div className="border border-slate-200 rounded-lg p-5 bg-slate-50/70 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
                  <div>
                    <div className="text-sm font-semibold text-slate-900">
                      {uploading
                        ? `Live Fabric Scan in Progress — ${
                            activeUploadFilename || 'Uploaded Sample'
                          }`
                        : `Inspection Complete — Section #${lastInspectedSection?.sectionIndex}`}
                    </div>

                    <div className="text-xs font-mono text-slate-500 mt-0.5">
                      {uploading
                        ? `Active Stage: ${
                            uploadStages.find(
                              (stage) => stage.state === 'active'
                            )?.label || 'Processing...'
                          }`
                        : `Total Time: ${
                            lastInspectedSection?.timings.totalMs ?? 0
                          } ms · Original Image Preserved`}
                    </div>
                  </div>

                  {lastInspectedSection && !uploading && (
                    <div className="flex flex-wrap items-center gap-2">
                      {lastInspectedSection.visualInspection && (
                        <span
                          className={`inline-flex items-center px-2.5 py-1 rounded text-xs font-semibold border ${
                            lastInspectedSection.visualInspection.findings.length > 0
                              ? 'bg-red-50 text-red-900 border-red-200'
                              : 'bg-blue-50 text-blue-900 border-blue-200'
                          }`}
                        >
                          {lastInspectedSection.visualInspection.findings.length > 0
                            ? `Visual AI: ${Array.from(
                                new Set(
                                  lastInspectedSection.visualInspection.findings.map(
                                    (f) => f.displayName
                                  )
                                )
                              ).join(', ')} Circled`
                            : 'Visual AI: No 4-Class Defects Spotted'}
                        </span>
                      )}
                      <StatusLabel
                        status={lastInspectedSection.status}
                        defectBoxCount={lastInspectedSection.defectBoxes.length}
                      />
                    </div>
                  )}
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
                  {/* Left: Actual Uploaded Image + Real Scanning Overlay */}
                  <div className="lg:col-span-7 flex flex-col space-y-2">
                    {!uploading &&
                      lastInspectedSection &&
                      (lastInspectedSection.visualInspection?.annotatedImageUrl ||
                        lastInspectedSection.enhancedImageUrl ||
                        lastInspectedSection.annotatedImageUrl) && (
                        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                          {lastInspectedSection.visualInspection?.annotatedImageUrl && (
                            <button
                              onClick={() => setPreviewVariant('visual')}
                              className={`px-2.5 py-1 rounded border font-medium ${
                                previewVariant === 'visual'
                                  ? 'bg-blue-700 text-white border-blue-700'
                                  : 'bg-white text-slate-700 border-slate-300'
                              }`}
                            >
                              Circled AI Defect Markup
                            </button>
                          )}

                          {lastInspectedSection.annotatedImageUrl && (
                            <button
                              onClick={() =>
                                setPreviewVariant('localized')
                              }
                              className={`px-2.5 py-1 rounded border font-medium ${
                                previewVariant === 'localized'
                                  ? 'bg-slate-900 text-white border-slate-900'
                                  : 'bg-white text-slate-700 border-slate-300'
                              }`}
                            >
                              ONNX Defect-Localized
                            </button>
                          )}

                          {lastInspectedSection.enhancedImageUrl && (
                            <button
                              onClick={() =>
                                setPreviewVariant('enhanced')
                              }
                              className={`px-2.5 py-1 rounded border font-medium ${
                                previewVariant === 'enhanced'
                                  ? 'bg-slate-900 text-white border-slate-900'
                                  : 'bg-white text-slate-700 border-slate-300'
                              }`}
                            >
                              Illumination-Corrected
                            </button>
                          )}

                          <button
                            onClick={() => setPreviewVariant('original')}
                            className={`px-2.5 py-1 rounded border font-medium ${
                              previewVariant === 'original'
                                ? 'bg-slate-900 text-white border-slate-900'
                                : 'bg-white text-slate-700 border-slate-300'
                            }`}
                          >
                            Original Uploaded Image (unchanged)
                          </button>
                          {(lastInspectedSection.visualInspection?.annotatedImageUrl ||
                            lastInspectedSection.annotatedImageUrl) && (
                            <a
                              href={
                                (previewVariant === 'visual' &&
                                  lastInspectedSection.visualInspection?.annotatedImageUrl) ||
                                lastInspectedSection.annotatedImageUrl ||
                                lastInspectedSection.visualInspection?.annotatedImageUrl ||
                                '#'
                              }
                              download={`${session?.id || 'inspection'}-section-${lastInspectedSection.sectionIndex}-marked.png`}
                              className="px-2.5 py-1 rounded border border-blue-200 bg-blue-50 text-blue-800 font-medium hover:bg-blue-100"
                            >
                              Download marked photo
                            </a>
                          )}
                        </div>
                      )}

                    <div className="relative aspect-[4/3] bg-slate-950 rounded-lg overflow-hidden border border-slate-300">
                      <img
                        src={
                          !uploading && lastInspectedSection
                            ? previewVariant === 'visual' &&
                              lastInspectedSection.visualInspection?.annotatedImageUrl
                              ? lastInspectedSection.visualInspection.annotatedImageUrl
                              : previewVariant === 'localized' &&
                                  lastInspectedSection.annotatedImageUrl
                                ? lastInspectedSection.annotatedImageUrl
                                : previewVariant === 'enhanced' &&
                                    lastInspectedSection.enhancedImageUrl
                                  ? lastInspectedSection.enhancedImageUrl
                                  : lastInspectedSection.visualInspection?.annotatedImageUrl ||
                                    lastInspectedSection.annotatedImageUrl ||
                                    lastInspectedSection.originalImageUrl ||
                                    activeUploadPreviewUrl
                            : activeUploadPreviewUrl
                        }
                        alt={
                          activeUploadFilename || 'Uploaded fabric sample'
                        }
                        className="w-full h-full object-contain bg-slate-950"
                      />

                      {/* Real-time scanning overlay shown only during inference */}
                      {(uploading || visualInspecting) && (
                        <div className="absolute inset-0 pointer-events-none">
                          <div className="absolute inset-0 bg-slate-950/25" />

                          {/* Subtle corner alignment reticles */}
                          <div className="absolute top-3 left-3 w-5 h-5 border-t-2 border-l-2 border-cyan-400" />
                          <div className="absolute top-3 right-3 w-5 h-5 border-t-2 border-r-2 border-cyan-400" />
                          <div className="absolute bottom-3 left-3 w-5 h-5 border-b-2 border-l-2 border-cyan-400" />
                          <div className="absolute bottom-3 right-3 w-5 h-5 border-b-2 border-r-2 border-cyan-400" />

                          {/* Compositor-only moving horizontal scan beam */}
                          <div className="animate-loom-scan absolute inset-x-0 top-0 h-16 bg-gradient-to-b from-cyan-400/0 via-cyan-400/35 to-cyan-300/80 border-b-2 border-cyan-300" />

                          {/* Bottom live stage scrim */}
                          <div className="absolute bottom-3 left-3 right-3 px-3.5 py-2.5 rounded-lg bg-slate-950/85 border border-cyan-400/40 backdrop-blur-sm flex items-center justify-between gap-3 text-xs text-white">
                            <div className="flex items-center gap-2 min-w-0">
                              <Loader2 className="w-3.5 h-3.5 text-cyan-300 animate-spin shrink-0" />

                              <span className="font-medium truncate">
                                {uploadStages.find(
                                  (stage) => stage.state === 'active'
                                )?.label || 'Processing image...'}
                              </span>
                            </div>

                            <span className="font-mono text-[11px] text-cyan-200 tabular-nums shrink-0">
                              {
                                uploadStages.filter(
                                  (stage) =>
                                    stage.state === 'completed' ||
                                    stage.state === 'skipped'
                                ).length
                              }
                              /{uploadStages.length} stages
                            </span>
                          </div>
                        </div>
                      )}
                    </div>

                    {!uploading && lastInspectedSection && (
                      <div className="text-[11px] text-slate-600 bg-slate-100 border border-slate-200 rounded px-3 py-1.5">
                        Defect and material models use the unchanged original.
                        {lastInspectedSection.enhancedImageUrl
                          ? ' The illumination-corrected copy is optional comparison only.'
                          : ' No corrected comparison was generated.'}
                      </div>
                    )}
                  </div>

                  {/* Right: Live 7-Stage Pipeline Status & Inline Results */}
                  <div className="lg:col-span-5 flex flex-col justify-between space-y-4">
                    <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-2.5">
                      <div className="text-xs font-semibold text-slate-900 border-b border-slate-100 pb-2">
                        Inspection Pipeline Stages
                      </div>

                      <ul className="space-y-2 text-xs">
                        {uploadStages.map((stage) => (
                          <li
                            key={stage.stage}
                            className="flex items-start justify-between gap-2"
                          >
                            <div className="flex items-start gap-2 min-w-0">
                              {stage.state === 'completed' ? (
                                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0 mt-0.5" />
                              ) : stage.state === 'active' ? (
                                <Loader2 className="w-3.5 h-3.5 text-blue-600 animate-spin shrink-0 mt-0.5" />
                              ) : stage.state === 'warning' ? (
                                <AlertTriangle className="w-3.5 h-3.5 text-amber-600 shrink-0 mt-0.5" />
                              ) : stage.state === 'failed' ? (
                                <XCircle className="w-3.5 h-3.5 text-red-600 shrink-0 mt-0.5" />
                              ) : (
                                <Clock className="w-3.5 h-3.5 text-slate-400 shrink-0 mt-0.5" />
                              )}

                              <div className="min-w-0">
                                <div
                                  className={`font-medium ${
                                    stage.state === 'pending'
                                      ? 'text-slate-400'
                                      : 'text-slate-900'
                                  }`}
                                >
                                  {stage.label}
                                </div>

                                <div className="text-[11px] text-slate-500 break-words">
                                  {stage.detail}
                                </div>
                              </div>
                            </div>

                            {stage.elapsedMs !== undefined && (
                              <span className="font-mono tabular-nums text-[11px] text-slate-500 shrink-0">
                                {stage.elapsedMs} ms
                              </span>
                            )}
                          </li>
                        ))}
                      </ul>
                    </div>

                    {!uploading && lastInspectedSection && (
                      <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3 text-xs">
                        {lastInspectedSection.qualityMetrics.fabricColor && (
                          <div className="flex items-center justify-between gap-3 p-2.5 rounded bg-slate-50 border border-slate-200">
                            <div>
                              <div className="text-slate-500 text-[11px]">
                                Estimated Cloth Color
                              </div>
                              <div className="font-medium text-slate-900 mt-0.5">
                                {lastInspectedSection.qualityMetrics.fabricColor.name}{' '}
                                <span className="font-mono text-[11px] text-slate-500">
                                  ({lastInspectedSection.qualityMetrics.fabricColor.hex})
                                </span>
                              </div>
                              <div className="text-[10px] text-slate-500">
                                {lastInspectedSection.qualityMetrics.fabricColor.lightingNote}
                              </div>
                            </div>
                            <span
                              className="w-7 h-7 rounded-md border border-slate-300 shrink-0"
                              style={{
                                backgroundColor:
                                  lastInspectedSection.qualityMetrics.fabricColor.hex,
                              }}
                            />
                          </div>
                        )}

                        <div className="grid grid-cols-2 gap-2.5">
                          <div>
                            <div className="text-slate-500 text-[11px]">
                              Experimental Visual Fabric Category
                            </div>

                            <div className="font-medium text-slate-900 mt-0.5">
                              {formatExperimentalMaterialPrediction(
                                lastInspectedSection.materialPrediction,
                                lastInspectedSection.materialConfidence,
                                lastInspectedSection.materialProbabilities
                              )}
                            </div>
                            <div className="text-[10px] text-slate-500 mt-1">
                              Appearance-based output only; fiber composition is not verified.
                            </div>
                          </div>

                          <div>
                            <div className="text-slate-500 text-[11px]">
                              Visual AI Primary Defect Result
                            </div>

                            <div className="font-medium text-slate-900 mt-0.5">
                              {visualInspecting && !lastInspectedSection.visualInspection
                                ? 'Scanning photo...'
                                : lastInspectedSection.visualInspection
                                  ? lastInspectedSection.visualInspection.findings.length > 0
                                    ? Array.from(
                                        new Set(
                                          lastInspectedSection.visualInspection.findings.map(
                                            (f) => f.displayName
                                          )
                                        )
                                      ).join(' · ')
                                    : 'No Stains, Holes, Broken Threads, or Oil Spots spotted'
                                  : lastInspectedSection.defectCategory
                                    ? `${formatDefectDisplayName(
                                        lastInspectedSection.defectCategory
                                      )} (${(
                                        (lastInspectedSection.confidence || 0) * 100
                                      ).toFixed(1)}% ONNX cue)`
                                    : lastInspectedSection.status}
                            </div>
                          </div>
                        </div>

                        <div className="border-t border-slate-100 pt-2 space-y-2">
                          <div className="flex items-center justify-between gap-2">
                            <div className="font-semibold text-slate-900">
                              Visual AI Defect Markup (Stains · Holes · Broken Threads · Oil Spots)
                            </div>
                            {session && (
                              <button
                                onClick={() =>
                                  void runVisualInspectForSection(
                                    session.id,
                                    lastInspectedSection
                                  )
                                }
                                disabled={visualInspecting}
                                className="inline-flex items-center gap-1 px-2.5 py-1 rounded border border-blue-200 bg-blue-50 text-blue-800 font-medium hover:bg-blue-100 disabled:opacity-50"
                              >
                                <RefreshCw
                                  className={`w-3 h-3 ${visualInspecting ? 'animate-spin' : ''}`}
                                />
                                {visualInspecting
                                  ? 'Inspecting...'
                                  : lastInspectedSection.visualInspection
                                    ? 'Re-run Visual Markup'
                                    : 'Mark Defects on Image'}
                              </button>
                            )}
                          </div>

                          {visualInspectError && (
                            <div className="p-2 rounded bg-red-50 border border-red-200 text-[11px] text-red-800">
                              {visualInspectError}
                            </div>
                          )}

                          {visualInspecting && !lastInspectedSection.visualInspection && (
                            <div className="p-2.5 rounded bg-blue-50 border border-blue-200 text-[11px] text-blue-900 flex items-center gap-2">
                              <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                              Inspecting uploaded fabric photo for Stains, Holes, Broken Threads, and Oil Spots...
                            </div>
                          )}

                          {lastInspectedSection.visualInspection && (
                            <div className="space-y-2">
                              <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                                {(
                                  [
                                    { key: 'stain', title: 'Stains' },
                                    { key: 'hole', title: 'Holes' },
                                    { key: 'broken_end', title: 'Broken Threads' },
                                    { key: 'oil_spot', title: 'Oil Spots' },
                                  ] as const
                                ).map((cat) => {
                                  const count = lastInspectedSection.visualInspection!.findings.filter(
                                    (f) => f.label === cat.key
                                  ).length;
                                  return (
                                    <div
                                      key={cat.key}
                                      className={`p-2 rounded border ${
                                        count > 0
                                          ? 'bg-red-50 border-red-200 text-red-950'
                                          : 'bg-slate-50 border-slate-200 text-slate-600'
                                      }`}
                                    >
                                      <div className="font-semibold text-[11px]">{cat.title}</div>
                                      <div className="text-[10px] font-mono mt-0.5">
                                        {count > 0 ? `${count} circled` : 'None spotted'}
                                      </div>
                                    </div>
                                  );
                                })}
                              </div>

                              <div className="p-2.5 rounded bg-slate-50 border border-slate-200 text-[11px] text-slate-800 space-y-1">
                                <div>
                                  <span className="font-semibold">Visual Summary:</span>{' '}
                                  {lastInspectedSection.visualInspection.summary}
                                </div>
                                {lastInspectedSection.visualInspection.materialAssessment && (
                                  <div>
                                    <span className="font-semibold">Visual Material Note:</span>{' '}
                                    {lastInspectedSection.visualInspection.materialAssessment}
                                  </div>
                                )}
                                {lastInspectedSection.visualInspection.modelDiagnosticNote && (
                                  <div className="text-slate-600">
                                    <span className="font-semibold">Model Diagnostic:</span>{' '}
                                    {lastInspectedSection.visualInspection.modelDiagnosticNote}
                                  </div>
                                )}
                              </div>

                              {lastInspectedSection.visualInspection.findings.map((finding) => (
                                <div
                                  key={finding.regionNumber}
                                  className="p-2 rounded bg-blue-50/50 border border-blue-200 text-[11px] space-y-0.5"
                                >
                                  <div className="font-semibold text-slate-900">
                                    #{finding.regionNumber} · {finding.displayName} (
                                    {Math.round(finding.confidence * 100)}%)
                                  </div>
                                  <div className="text-slate-700">{finding.reason}</div>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>

                        <div className="border-t border-slate-200 pt-2.5 space-y-2 rounded-md bg-slate-50/80 p-2.5">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="font-semibold text-[11px] text-slate-700">
                              Local ONNX 3-Class Model Status (
                              {lastInspectedSection.localizationMode === 'pending'
                                ? 'Localizer Pending'
                                : lastInspectedSection.status}
                              )
                            </span>
                            {lastInspectedSection.defectCategory && (
                              <span className="font-mono text-[10px] text-slate-600">
                                Classifier cue: {formatDefectDisplayName(lastInspectedSection.defectCategory)} (
                                {((lastInspectedSection.confidence || 0) * 100).toFixed(1)}%)
                              </span>
                            )}
                          </div>

                          {lastInspectedSection.visualInspection &&
                            lastInspectedSection.defectCategory === 'oil_spot' &&
                            !lastInspectedSection.visualInspection.findings.some(
                              (f) => f.label === 'oil_spot'
                            ) && (
                              <div className="rounded border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[11px] text-amber-900">
                                Shadow vs. Oil Spot Check: The whole-image ONNX classifier guessed Oil Spot (often triggered by cloth crease/fold shadows), whereas Visual AI confirmed no Oil Spot on this fabric.
                              </div>
                            )}

                          {(!lastInspectedSection.visualInspection ||
                            lastInspectedSection.defectBoxes.length > 0) && (
                            <div className="grid grid-cols-3 gap-2">
                              {summarizeDefectChecks(
                                lastInspectedSection,
                                settings.confidenceThreshold
                              ).map((item) => (
                                <div
                                  key={item.label}
                                  className={`p-2 rounded border ${
                                    item.flagged
                                      ? 'bg-amber-50 border-amber-200 text-amber-950'
                                      : 'bg-white border-slate-200 text-slate-600'
                                  }`}
                                >
                                  <div className="font-semibold text-[11px]">
                                    {item.displayName}
                                  </div>
                                  <div className="text-[10px] mt-0.5">{item.statusText}</div>
                                </div>
                              ))}
                            </div>
                          )}

                          {lastInspectedSection.classProbabilities.length > 0 && (
                            <div className="space-y-1">
                              <div className="font-medium text-slate-700 text-[11px]">
                                ONNX Whole-Image Probabilities (Not Location-Verified)
                              </div>

                              <div className="grid grid-cols-2 gap-x-3 gap-y-0.5 font-mono text-[11px] text-slate-600">
                                {lastInspectedSection.classProbabilities
                                  .slice(0, 6)
                                  .map((probability) => (
                                    <div
                                      key={probability.label}
                                      className="flex justify-between"
                                    >
                                      <span className="truncate">
                                        {formatDefectDisplayName(probability.label)}
                                      </span>

                                      <span className="tabular-nums">
                                        {(probability.probability * 100).toFixed(1)}%
                                      </span>
                                    </div>
                                  ))}
                              </div>
                            </div>
                          )}

                          {!lastInspectedSection.visualInspection &&
                            getUnlocalizedClassifierMessage(
                              lastInspectedSection.defectCategory,
                              lastInspectedSection.confidence,
                              lastInspectedSection.defectBoxes
                            ) && (
                              <div className="rounded border border-amber-200 bg-amber-50 px-3 py-2 text-[11px] font-medium text-amber-900">
                                {getUnlocalizedClassifierMessage(
                                  lastInspectedSection.defectCategory,
                                  lastInspectedSection.confidence,
                                  lastInspectedSection.defectBoxes
                                )}
                              </div>
                            )}

                          <div className="text-[10px] text-slate-500">
                            ONNX localized counts:{' '}
                            {countDefectsByLabel(lastInspectedSection.defectBoxes, true)
                              .map(({ label, count }) => `${formatDefectDisplayName(label)}: ${count}`)
                              .join(' · ')}
                          </div>
                        </div>

                        {lastInspectedSection.defectBoxes.length > 0 ? (
                          <div className="space-y-1 border-t border-slate-100 pt-2">
                            <div className="font-medium text-slate-800">
                              ONNX Localization Candidates (
                              {lastInspectedSection.defectBoxes.length})
                            </div>
                            <div className="text-[10px] text-slate-500">
                              Confidence is a model score, not verified accuracy. Visually confirm each region.
                            </div>

                            {lastInspectedSection.defectBoxes.map(
                              (box, index) => {
                                const m = getDefectBoxGeometryMetrics(
                                  box,
                                  lastInspectedSection.qualityMetrics.resolution
                                );
                                return (
                                  <div
                                    key={index}
                                    className="font-mono text-[11px] text-slate-700 space-y-0.5 p-2 rounded bg-red-50/50 border border-red-200"
                                  >
                                    <div className="font-semibold text-red-950">
                                      #{box.regionNumber || index + 1} · Class: {formatDefectDisplayName(box.label)} ({box.label}) · Confidence: {(box.confidence * 100).toFixed(1)}%
                                    </div>
                                    <div className="text-[10px] text-slate-700">
                                      Top: {m.topPct}%{m.topPx !== null ? ` (${m.topPx}px)` : ''} · Left: {m.leftPct}%{m.leftPx !== null ? ` (${m.leftPx}px)` : ''} · Width: {m.widthPct}%{m.widthPx !== null ? ` (${m.widthPx}px)` : ''} · Height: {m.heightPct}%{m.heightPx !== null ? ` (${m.heightPx}px)` : ''}
                                    </div>
                                  </div>
                                );
                              }
                            )}
                          </div>
                        ) : (
                          <div className="text-[11px] text-slate-500 border-t border-slate-100 pt-2">
                            {lastInspectedSection.localizationMode === 'pending'
                              ? lastInspectedSection.visualInspection
                                ? 'ONNX Localizer: Pending trained defect_localizer_finetuned.onnx (Visual AI Defect Markup above circled visible defects).'
                                : 'ONNX Localizer: Pending trained defect_localizer_finetuned.onnx model.'
                              : lastInspectedSection.status ===
                                  'No Defect Detected (Not Certified)'
                                ? 'ONNX Localizer: No defect confidently detected.'
                                : lastInspectedSection.localizationMode ===
                                    'none'
                                  ? 'ONNX Localizer: No defect confidently detected.'
                                  : 'ONNX Localizer: Pending trained defect_localizer_finetuned.onnx model (Visual AI Defect Markup above is active).'}
                          </div>
                        )}

                        {lastInspectedSection.status === 'Model Pending' && (
                          <div className="p-2.5 rounded bg-amber-50 border border-amber-200 text-[11px] text-amber-900">
                            Section saved & quality scored, but{' '}
                            <span className="font-mono">
                              defect_classifier_cond.onnx
                            </span>{' '}
                            is not loaded yet. Upload a trained ONNX classifier
                            in{' '}
                            <button
                              onClick={onOpenModels}
                              className="underline font-semibold hover:text-amber-950"
                            >
                              Models
                            </button>{' '}
                            and click Re-run Inference.
                          </div>
                        )}

                        <button
                          onClick={onViewResults}
                          className="w-full py-2 px-3 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700 transition-colors"
                        >
                          Open Full Results & Export Report
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

          {uploadError && (
            <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-xs text-red-800 flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>{uploadError}</span>
            </div>
          )}

          {batchQualityRejections.length > 0 && (
            <div className="p-4 rounded-lg bg-red-50 border border-red-300 text-xs text-red-900 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="font-semibold flex items-center gap-2">
                  <AlertTriangle className="w-4 h-4 text-red-700 shrink-0" />
                  <span>
                    Quality Gate Rejected {batchQualityRejections.length} Image(s) — Review or Run With Quality Warning
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={() => void handleOverrideBatchRejections()}
                    disabled={uploading}
                    className="px-3 py-1.5 rounded bg-amber-700 text-white font-medium hover:bg-amber-800 disabled:opacity-50"
                  >
                    Inspect Rejected Image(s) Anyway (With Warning)
                  </button>
                  <button
                    onClick={() => setBatchQualityRejections([])}
                    className="text-red-700 hover:text-red-900 font-medium"
                  >
                    Dismiss
                  </button>
                </div>
              </div>
              <p className="text-red-800">
                Poor lighting, severe shadows, blur, or excessive noise were paused at the Quality Gate. Retake clearer images or click above to inspect with warnings recorded:
              </p>
              <ul className="space-y-1 list-disc pl-5 text-red-900">
                {batchQualityRejections.map((item) => (
                  <li key={item.name}>
                    <span className="font-mono font-medium">{item.name}</span>
                    {item.qualityMetrics?.fabricColor
                      ? ` · Cloth Color: ${item.qualityMetrics.fabricColor.name} (${item.qualityMetrics.fabricColor.hex})`
                      : ''}
                    : {item.reasons.join(' ')}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {pendingWarningUpload &&
            (() => {
              const qm = pendingWarningUpload.qualityMetrics;
              const isSevere = qm.qualitySeverity === 'severe_failure';
              const canCorrect =
                qm.enhancementRecommendation?.appropriate === true;

              const containerStyle = isSevere
                ? 'bg-red-50/70 border-red-300'
                : 'bg-amber-50/80 border-amber-300';

              const headingColor = isSevere
                ? 'text-red-900'
                : 'text-amber-950';

              const textColor = isSevere
                ? 'text-red-800'
                : 'text-amber-900';

              return (
                <div
                  className={`p-5 rounded-lg border space-y-4 ${containerStyle}`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-black/10 pb-3">
                    <div className="flex items-center gap-2">
                      <AlertTriangle
                        className={`w-5 h-5 shrink-0 ${
                          isSevere ? 'text-red-700' : 'text-amber-700'
                        }`}
                      />

                      <div>
                        <div className={`text-sm font-semibold ${headingColor}`}>
                          {isSevere
                            ? 'Severe Image Quality Issue — Recapture Recommended'
                            : 'Minor Image Quality Warning Detected'}
                        </div>

                        <div className={`text-xs font-mono ${textColor}`}>
                          Condition: {qm.imageCondition} · Uniformity{' '}
                          {(qm.lightingUniformity * 100).toFixed(0)}% ·
                          Brightness {qm.brightness}/255
                          {qm.shadowRegion
                            ? ` · Darkest region: ${qm.shadowRegion}`
                            : ''}
                          {qm.fabricColor
                            ? ` · Cloth color: ${qm.fabricColor.name} (${qm.fabricColor.hex})`
                            : ''}
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
                    {/* Affected Image Preview */}
                    {pendingWarningUpload.previewDataUrl && (
                      <div className="lg:col-span-4 space-y-1.5">
                        <div className={`text-xs font-medium ${headingColor}`}>
                          Affected Uploaded Image (
                          {pendingWarningUpload.file.name})
                        </div>

                        <div className="aspect-[4/3] bg-slate-900 rounded-lg overflow-hidden border border-black/15">
                          <img
                            src={pendingWarningUpload.previewDataUrl}
                            alt="Uploaded fabric image with quality warning"
                            className="w-full h-full object-cover"
                          />
                        </div>

                        <p className={`text-[11px] ${textColor}`}>
                          Note: Uneven lighting is a capture warning and is
                          never treated as a fabric defect.
                        </p>
                      </div>
                    )}

                    {/* Plain-language explanation & practical instructions */}
                    <div
                      className={`${
                        pendingWarningUpload.previewDataUrl
                          ? 'lg:col-span-8'
                          : 'lg:col-span-12'
                      } space-y-3`}
                    >
                      <p className={`text-xs ${textColor}`}>
                        {pendingWarningUpload.message}
                      </p>

                      <div className="space-y-2.5">
                        {(qm.issues || []).map((issue, index) => (
                          <div
                            key={index}
                            className="p-3 rounded-lg bg-white/90 border border-black/10 space-y-1.5"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-xs font-semibold text-slate-900">
                                {issue.title}
                              </span>

                              <span
                                className={`text-[11px] font-mono font-medium ${
                                  issue.severity === 'severe'
                                    ? 'text-red-700'
                                    : 'text-amber-700'
                                }`}
                              >
                                {issue.severity === 'severe'
                                  ? 'Severe Issue'
                                  : 'Minor Warning'}
                              </span>
                            </div>

                            <p className="text-xs text-slate-700">
                              {issue.explanation}
                            </p>

                            <div className="pt-1">
                              <div className="text-[11px] font-medium text-slate-800">
                                How to fix this:
                              </div>

                              <ul className="mt-1 space-y-0.5 text-xs text-slate-700 list-disc pl-4">
                                {issue.suggestions.map((tip, tipIndex) => (
                                  <li key={tipIndex}>{tip}</li>
                                ))}
                              </ul>
                            </div>
                          </div>
                        ))}
                      </div>

                      {/* Illumination Correction Assessment */}
                      {qm.enhancementRecommendation && (
                        <div className="p-3 rounded-lg bg-white/80 border border-slate-200 text-xs space-y-1">
                          <div className="font-semibold text-slate-900">
                            Illumination Correction Evaluation
                          </div>

                          <p className="text-slate-700">
                            {qm.enhancementRecommendation.reason}
                          </p>

                          {canCorrect && (
                            <p className="text-[11px] font-mono text-slate-500">
                              Method: {qm.enhancementRecommendation.method}
                              (original image preserved separately)
                            </p>
                          )}
                        </div>
                      )}

                      <div className="p-3 rounded-lg bg-white/80 border border-slate-200 text-xs space-y-1">
                        <div className="font-semibold text-slate-900">
                          Why is Captured Fabric Sections still{' '}
                          {session?.sections.length || 0}?
                        </div>

                        <p className="text-slate-700">
                          Inspection is paused at the Quality Gate so you can
                          review lighting warnings before committing a section.
                          Choose{' '}
                          {canCorrect && !isSevere ? (
                            <span className="font-semibold">
                              Apply Safe Illumination Correction & Continue
                            </span>
                          ) : null}
                          {canCorrect && !isSevere ? ' or ' : ''}
                          <span className="font-semibold">
                            Continue with Original
                          </span>{' '}
                          below to run preprocessing & ONNX inference and
                          record the section.
                          {models.filter((model) => model.loaded).length ===
                            0 && (
                            <span className="block mt-1 text-amber-800">
                              Active models: 0 / {models.length || 3} in
                              models/ — quality & illumination processing will
                              complete, while defect/material outputs remain
                              Model Pending until trained .onnx files are
                              uploaded.
                            </span>
                          )}
                        </p>
                      </div>
                    </div>
                  </div>

                  {isSevere && (
                    <label className="flex items-center gap-2 text-xs text-red-900 cursor-pointer pt-1">
                      <input
                        type="checkbox"
                        checked={severeOverrideAck}
                        onChange={(e) =>
                          setSevereOverrideAck(e.target.checked)
                        }
                        className="rounded border-red-400"
                      />
                      I understand this image is unsuitable for reliable
                      analysis and want to log it manually with severe warnings
                      recorded.
                    </label>
                  )}

                  <div className="flex flex-wrap items-center gap-2.5 pt-1">
                    <button
                      onClick={() => fileInputRef.current?.click()}
                      disabled={uploading}
                      className="px-3.5 py-2 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700"
                    >
                      Upload Another Image
                    </button>

                    <button
                      onClick={() => {
                        setPendingWarningUpload(null);
                        setMode('webcam');
                        void startCamera();
                      }}
                      disabled={uploading}
                      className="px-3.5 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 rounded-lg hover:bg-slate-50"
                    >
                      Retake with Camera
                    </button>

                    {canCorrect && !isSevere && (
                      <button
                        onClick={() =>
                          void handleFileUpload(
                            pendingWarningUpload.file,
                            true,
                            true
                          )
                        }
                        disabled={uploading}
                        className="px-3.5 py-2 text-xs font-medium text-white bg-slate-900 rounded-lg hover:bg-slate-800"
                      >
                        Apply Safe Illumination Correction & Continue
                      </button>
                    )}

                    <button
                      onClick={() =>
                        void handleFileUpload(
                          pendingWarningUpload.file,
                          true,
                          false,
                          isSevere && severeOverrideAck
                        )
                      }
                      disabled={
                        uploading || (isSevere && !severeOverrideAck)
                      }
                      className="px-3.5 py-2 text-xs font-medium text-white bg-amber-700 rounded-lg hover:bg-amber-800 disabled:opacity-40"
                    >
                      Continue with Original (Record Warning)
                    </button>

                    <button
                      onClick={() => {
                        setPendingWarningUpload(null);
                        setSevereOverrideAck(false);
                      }}
                      className="px-3 py-2 text-xs font-medium text-slate-600 hover:text-slate-900"
                    >
                      Dismiss
                    </button>
                  </div>
                </div>
              );
            })()}
        </div>
      ) : mode === 'video' ? (
        /* Video Upload Inspection Panel */
        <div className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
          <div className="flex flex-col md:flex-row md:items-start justify-between gap-4">
            <div className="max-w-xl space-y-2">
              <h2 className="text-base font-semibold text-slate-900">
                Upload Fabric Video for Frame-by-Frame Defect Inspection
              </h2>
              <p className="text-xs text-slate-600">
                Supports MP4, WebM, MOV, and OGG videos up to 150 MB. Extracts distinct frames
                across the video, analyzes defects and material via ONNX inference, marks red
                bounding boxes on detected defects, and combines all findings in one summary.
              </p>
            </div>
          </div>

          <label className="flex flex-col items-center justify-center border-2 border-dashed border-slate-300 rounded-lg p-8 cursor-pointer hover:border-blue-500 hover:bg-slate-50 transition-colors">
            <Film className="w-7 h-7 text-slate-400 mb-2.5" />
            <span className="text-sm font-medium text-slate-800">
              {videoProcessing
                ? videoProgress || 'Analyzing video frames...'
                : 'Select an MP4, WebM, or MOV Fabric Video'}
            </span>
            <span className="text-xs text-slate-500 mt-1">
              Samples non-duplicate frames across the video and highlights Oil Spots, Holes, and Broken Threads
            </span>
            <input
              ref={videoInputRef}
              type="file"
              accept="video/mp4,video/webm,video/quicktime,video/ogg,.mp4,.webm,.mov,.m4v,.ogg"
              disabled={videoProcessing}
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) {
                  void handleVideoUpload(file);
                }
                e.target.value = '';
              }}
              className="hidden"
            />
          </label>

          {videoProgress && (
            <div className="flex items-center gap-2 p-3 rounded-lg bg-blue-50 border border-blue-200 text-xs text-blue-900">
              {videoProcessing && <Loader2 className="w-4 h-4 animate-spin shrink-0" />}
              <span>{videoProgress}</span>
            </div>
          )}

          {videoError && (
            <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-xs text-red-800 flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>{videoError}</span>
            </div>
          )}

          {videoQualityRejections.length > 0 &&
            (() => {
              const bestFrame = [...videoQualityRejections].sort(
                (a, b) => b.qualityScore - a.qualityScore
              )[0];
              const bestColor = bestFrame?.qualityMetrics?.fabricColor;
              return (
                <div className="p-4 rounded-lg bg-amber-50 border border-amber-300 text-xs text-amber-950 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="font-semibold flex items-center gap-2">
                      <AlertTriangle className="w-4 h-4 text-amber-700 shrink-0" />
                      <span>
                        {videoQualityRejections.length} Video Frame(s) Held at Quality Gate
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        onClick={() => void handleOverrideVideoFrames('best')}
                        disabled={videoProcessing}
                        className="px-3 py-1.5 rounded-lg bg-slate-900 text-white font-medium hover:bg-slate-800 disabled:opacity-50"
                      >
                        Inspect Best Frame Anyway (With Quality Warning)
                      </button>
                      {videoQualityRejections.length > 1 && (
                        <button
                          onClick={() => void handleOverrideVideoFrames('all')}
                          disabled={videoProcessing}
                          className="px-3 py-1.5 rounded-lg bg-amber-700 text-white font-medium hover:bg-amber-800 disabled:opacity-50"
                        >
                          Inspect All {videoQualityRejections.length} Frames With Warnings
                        </button>
                      )}
                    </div>
                  </div>

                  {bestFrame && (
                    <div className="grid grid-cols-1 md:grid-cols-12 gap-3 bg-white/85 border border-amber-200 rounded-lg p-3 items-center">
                      {bestFrame.previewDataUrl && (
                        <div className="md:col-span-3 aspect-[4/3] bg-slate-950 rounded overflow-hidden border border-slate-200">
                          <img
                            src={bestFrame.previewDataUrl}
                            alt={`Best sampled frame (${bestFrame.label})`}
                            className="w-full h-full object-cover"
                          />
                        </div>
                      )}
                      <div className={bestFrame.previewDataUrl ? 'md:col-span-9 space-y-2' : 'md:col-span-12 space-y-2'}>
                        <div className="font-semibold text-slate-900">
                          Preliminary Readout — Best Available Frame: {bestFrame.label}
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                          <div className="p-2 rounded bg-slate-50 border border-slate-200 flex items-center justify-between gap-2">
                            <div>
                              <div className="text-[10px] text-slate-500">Estimated Cloth Color</div>
                              <div className="font-medium text-slate-900">
                                {bestColor ? `${bestColor.name} (${bestColor.hex})` : 'Unavailable'}
                              </div>
                            </div>
                            {bestColor && (
                              <span
                                className="w-5 h-5 rounded border border-slate-300 shrink-0"
                                style={{ backgroundColor: bestColor.hex }}
                              />
                            )}
                          </div>
                          <div className="p-2 rounded bg-slate-50 border border-slate-200">
                            <div className="text-[10px] text-slate-500">Lighting & Sharpness</div>
                            <div className="font-mono text-slate-900">
                              {bestFrame.qualityMetrics
                                ? `Uniformity ${Math.round(bestFrame.qualityMetrics.lightingUniformity * 100)}% · Sharpness ${bestFrame.qualityMetrics.sharpness}`
                                : 'Quality metrics unavailable'}
                            </div>
                          </div>
                          <div className="p-2 rounded bg-slate-50 border border-slate-200">
                            <div className="text-[10px] text-slate-500">Material & Defects</div>
                            <div className="text-slate-700">
                              Click <span className="font-semibold">Inspect Best Frame Anyway</span> above to run Cotton/Polyester & Hole/Oil Spot checks.
                            </div>
                          </div>
                        </div>
                      </div>
                    </div>
                  )}

                  <ul className="space-y-1 list-disc pl-5">
                    {videoQualityRejections.map((item) => (
                      <li key={item.label}>
                        <span className="font-mono font-medium">{item.label}</span>: {item.reasons.join(' ')}
                      </li>
                    ))}
                  </ul>
                </div>
              );
            })()}

          {!videoProcessing && lastInspectedSection && (
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-4 space-y-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-2">
                <div>
                  <div className="text-sm font-semibold text-slate-900">
                    Latest Analyzed Video Frame — Section #{lastInspectedSection.sectionIndex}
                  </div>
                  <div className="text-[11px] text-slate-500 font-mono">
                    {lastInspectedSection.qualityMetrics.imageCondition} · Uniformity{' '}
                    {Math.round(lastInspectedSection.qualityMetrics.lightingUniformity * 100)}% ·{' '}
                    {lastInspectedSection.timings.totalMs} ms
                  </div>
                </div>
                <StatusLabel
                  status={lastInspectedSection.status}
                  defectBoxCount={lastInspectedSection.defectBoxes.length}
                />
              </div>

              {lastInspectedSection.uploadWarning && (
                <div className="p-2.5 rounded bg-amber-50 border border-amber-200 text-[11px] text-amber-950">
                  <span className="font-semibold">Quality Warning Recorded:</span>{' '}
                  {lastInspectedSection.uploadWarning}
                </div>
              )}

              <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-start">
                <div className="md:col-span-4 aspect-[4/3] bg-slate-950 rounded-lg overflow-hidden border border-slate-200">
                  <img
                    src={
                      lastInspectedSection.visualInspection?.annotatedImageUrl ||
                      lastInspectedSection.annotatedImageUrl ||
                      lastInspectedSection.originalImageUrl
                    }
                    alt={`Analyzed video frame section ${lastInspectedSection.sectionIndex}`}
                    className="w-full h-full object-contain"
                  />
                </div>
                <div className="md:col-span-8 space-y-2.5">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                    <div className="p-2.5 rounded bg-white border border-slate-200 flex items-center justify-between gap-2">
                      <div>
                        <div className="text-[11px] text-slate-500">Estimated Cloth Color</div>
                        <div className="font-medium text-slate-900 mt-0.5">
                          {lastInspectedSection.qualityMetrics.fabricColor
                            ? `${lastInspectedSection.qualityMetrics.fabricColor.name} (${lastInspectedSection.qualityMetrics.fabricColor.hex})`
                            : 'Unavailable'}
                        </div>
                      </div>
                      {lastInspectedSection.qualityMetrics.fabricColor && (
                        <span
                          className="w-6 h-6 rounded border border-slate-300 shrink-0"
                          style={{
                            backgroundColor:
                              lastInspectedSection.qualityMetrics.fabricColor.hex,
                          }}
                        />
                      )}
                    </div>
                    <div className="p-2.5 rounded bg-white border border-slate-200">
                      <div className="text-[11px] text-slate-500">
                        Experimental Visual Material
                      </div>
                      <div className="font-medium text-slate-900 mt-0.5">
                        {formatExperimentalMaterialPrediction(
                          lastInspectedSection.materialPrediction,
                          lastInspectedSection.materialConfidence,
                          lastInspectedSection.materialProbabilities
                        )}
                      </div>
                    </div>
                  </div>

                  {lastInspectedSection.visualInspection ? (
                    <div className="p-2.5 rounded bg-blue-50/60 border border-blue-200 space-y-2">
                      <div className="font-semibold text-blue-950 text-[11px]">
                        Visual AI Defect Markup ({lastInspectedSection.visualInspection.findings.length} circled)
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                        {(
                          [
                            { key: 'stain', title: 'Stains' },
                            { key: 'hole', title: 'Holes' },
                            { key: 'broken_end', title: 'Broken Threads' },
                            { key: 'oil_spot', title: 'Oil Spots' },
                          ] as const
                        ).map((cat) => {
                          const count = lastInspectedSection.visualInspection!.findings.filter(
                            (f) => f.label === cat.key
                          ).length;
                          return (
                            <div
                              key={cat.key}
                              className={`p-2 rounded border ${
                                count > 0
                                  ? 'bg-red-50 border-red-200 text-red-950'
                                  : 'bg-white border-slate-200 text-slate-600'
                              }`}
                            >
                              <div className="font-semibold text-[11px]">{cat.title}</div>
                              <div className="text-[10px] font-mono mt-0.5">
                                {count > 0 ? `${count} circled` : 'None spotted'}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                      <div className="text-[11px] text-slate-800">
                        {lastInspectedSection.visualInspection.summary}
                      </div>
                    </div>
                  ) : (
                    <>
                      <div className="grid grid-cols-3 gap-2">
                        {summarizeDefectChecks(
                          lastInspectedSection,
                          settings.confidenceThreshold
                        ).map((item) => (
                          <div
                            key={item.label}
                            className={`p-2 rounded border ${
                              item.flagged
                                ? 'bg-amber-50 border-amber-200 text-amber-950'
                                : 'bg-white border-slate-200 text-slate-700'
                            }`}
                          >
                            <div className="font-semibold text-[11px]">{item.displayName}</div>
                            <div className="text-[10px] mt-0.5">{item.statusText}</div>
                          </div>
                        ))}
                      </div>

                      {getUnlocalizedClassifierMessage(
                        lastInspectedSection.defectCategory,
                        lastInspectedSection.confidence,
                        lastInspectedSection.defectBoxes
                      ) && (
                        <div className="rounded border border-amber-200 bg-amber-50 px-3 py-2 text-[11px] font-medium text-amber-900">
                          {getUnlocalizedClassifierMessage(
                            lastInspectedSection.defectCategory,
                            lastInspectedSection.confidence,
                            lastInspectedSection.defectBoxes
                          )}
                        </div>
                      )}
                    </>
                  )}
                </div>
              </div>
            </div>
          )}

          {videoPreviewUrl && (
            <div className="space-y-1.5">
              <div className="text-xs font-medium text-slate-700">
                Uploaded Video: {videoFilename}
              </div>
              <video
                src={videoPreviewUrl}
                controls
                className="w-full max-w-2xl rounded-lg border border-slate-200 bg-slate-950 aspect-video"
              />
            </div>
          )}
        </div>
      ) : null}

      {session && session.sections.length > 0 && (
        <BatchSummaryCard session={session} onViewResults={onViewResults} />
      )}

      {/* Multi-Section Strip */}
      <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Captured Fabric Sections ({session?.sections.length || 0})
            </h2>

            <p className="text-xs text-slate-500">
              Each section keeps independent quality scores, timestamps, and
              model outputs.
            </p>
          </div>

          {session && session.sections.length > 0 && (
            <div className="flex items-center gap-2">
              <button
                onClick={() => void handleAnalyzeAll()}
                disabled={isAnalyzingAll}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 rounded-lg hover:bg-slate-200 disabled:opacity-50"
              >
                {isAnalyzingAll ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <CheckCircle2 className="w-3.5 h-3.5" />
                )}
                Analyze All Sections
              </button>

              <button
                onClick={onViewResults}
                className="px-3 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-lg hover:bg-blue-700"
              >
                Open Full Results
              </button>
            </div>
          )}
        </div>

        {!session || session.sections.length === 0 ? (
          <p className="text-xs text-slate-500 py-6 text-center">
            No fabric sections captured in this session yet. Position fabric
            inside the inspection box or upload an image above.
          </p>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {session.sections.map((sec) => (
              <div
                key={sec.id}
                className="border border-slate-200 rounded-lg overflow-hidden flex flex-col justify-between bg-slate-50/40"
              >
                <div className="aspect-[4/3] bg-slate-200 relative overflow-hidden">
                  <img
                    src={
                      sec.visualInspection?.annotatedImageUrl ||
                      sec.annotatedImageUrl ||
                      sec.originalImageUrl
                    }
                    alt={`Fabric section ${sec.sectionIndex}`}
                    className="w-full h-full object-cover"
                  />

                  <span className="absolute top-2 left-2 px-2 py-0.5 rounded bg-slate-950/80 text-white text-[11px] font-mono">
                    Section {sec.sectionIndex}
                  </span>
                </div>

                <div className="p-3 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <StatusLabel status={sec.status} defectBoxCount={sec.defectBoxes.length} />

                    <span className="text-[11px] font-mono tabular-nums text-slate-500">
                      {sec.timings.totalMs} ms
                    </span>
                  </div>

                  <div className="text-xs text-slate-700 truncate">
                    {sec.defectCategory
                      ? `${formatDefectDisplayName(sec.defectCategory)} (${(
                          (sec.confidence || 0) * 100
                        ).toFixed(1)}%)`
                      : 'Awaiting trained classifier'}
                  </div>

                  <div className="text-[11px] text-slate-500 font-mono truncate">
                    {sec.qualityMetrics.fabricColor
                      ? `${sec.qualityMetrics.fabricColor.name} · `
                      : ''}
                    {sec.qualityMetrics.imageCondition} · Bright{' '}
                    {sec.qualityMetrics.brightness}
                  </div>

                  <div className="flex items-center justify-between pt-2 border-t border-slate-200/80 text-xs">
                    <button
                      onClick={() => {
                        setMode('webcam');
                        setRetakeTargetId(sec.id);
                      }}
                      className="text-blue-600 hover:text-blue-800 font-medium"
                    >
                      Retake
                    </button>

                    <button
                      onClick={onViewResults}
                      className="text-slate-700 hover:text-slate-900 font-medium"
                    >
                      Review
                    </button>

                    <button
                      onClick={() => void handleDeleteSection(sec.id)}
                      aria-label={`Delete section ${sec.sectionIndex}`}
                      className="text-red-600 hover:text-red-800 inline-flex items-center gap-1"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}