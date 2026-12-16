import { computeDHash, hammingHex } from './cvQuality';

export interface ExtractedVideoFrame {
  index: number;
  totalTargets: number;
  timestampSec: number;
  width: number;
  height: number;
  blob: Blob;
  previewUrl: string;
}

function measureGraySharpness(rgba: Uint8ClampedArray, size: number): { gray: Uint8Array; sharpness: number } {
  const n = size * size;
  const gray = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    gray[i] = Math.round(0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]);
  }
  let lapSum = 0;
  let lapSqSum = 0;
  let count = 0;
  for (let row = 1; row < size - 1; row++) {
    for (let col = 1; col < size - 1; col++) {
      const idx = row * size + col;
      const lap =
        4 * gray[idx] - gray[idx - size] - gray[idx + size] - gray[idx - 1] - gray[idx + 1];
      lapSum += lap;
      lapSqSum += lap * lap;
      count++;
    }
  }
  const mean = lapSum / Math.max(1, count);
  const sharpness = Math.max(0, lapSqSum / Math.max(1, count) - mean * mean);
  return { gray, sharpness };
}

function seekVideo(video: HTMLVideoElement, timeSec: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const onSeeked = () => {
      cleanup();
      resolve();
    };
    const onError = () => {
      cleanup();
      reject(new Error('Failed to seek video frame.'));
    };
    const timer = window.setTimeout(() => {
      cleanup();
      resolve();
    }, 3000);
    const cleanup = () => {
      window.clearTimeout(timer);
      video.removeEventListener('seeked', onSeeked);
      video.removeEventListener('error', onError);
    };
    video.addEventListener('seeked', onSeeked);
    video.addEventListener('error', onError);
    video.currentTime = timeSec;
  });
}

export async function extractVideoFrames(
  file: File,
  options: {
    maxFrames?: number;
    duplicateHammingThreshold?: number;
    onProgress?: (message: string) => void;
  } = {}
): Promise<ExtractedVideoFrame[]> {
  const maxFrames = options.maxFrames ?? 8;
  const dupThreshold = options.duplicateHammingThreshold ?? 4;

  const videoUrl = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  video.src = videoUrl;

  try {
    await new Promise<void>((resolve, reject) => {
      const onLoaded = () => {
        video.removeEventListener('loadeddata', onLoaded);
        video.removeEventListener('error', onError);
        resolve();
      };
      const onError = () => {
        video.removeEventListener('loadeddata', onLoaded);
        video.removeEventListener('error', onError);
        reject(new Error('Unable to decode this video format in the browser. Try MP4 (H.264) or WebM.'));
      };
      video.addEventListener('loadeddata', onLoaded);
      video.addEventListener('error', onError);
    });

    const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 2;
    const width = video.videoWidth || 640;
    const height = video.videoHeight || 480;
    if (width < 32 || height < 32) {
      throw new Error('Video dimensions are too small for inspection.');
    }

    const sampleCount = Math.min(maxFrames, Math.max(3, Math.ceil(duration)));
    const fullCanvas = document.createElement('canvas');
    fullCanvas.width = width;
    fullCanvas.height = height;
    const fullCtx = fullCanvas.getContext('2d');
    if (!fullCtx) throw new Error('Canvas 2D context unavailable.');

    const smallSize = 128;
    const smallCanvas = document.createElement('canvas');
    smallCanvas.width = smallSize;
    smallCanvas.height = smallSize;
    const smallCtx = smallCanvas.getContext('2d', { willReadFrequently: true });
    if (!smallCtx) throw new Error('Analysis canvas unavailable.');

    const frames: ExtractedVideoFrame[] = [];
    let lastHash: string | null = null;

    for (let i = 0; i < sampleCount; i++) {
      const ratio = sampleCount === 1 ? 0.5 : 0.06 + (0.88 * i) / (sampleCount - 1);
      const t = Math.min(Math.max(0, duration * ratio), Math.max(0, duration - 0.05));
      options.onProgress?.(`Extracting video frame ${i + 1} of ${sampleCount} (${t.toFixed(1)}s)...`);
      await seekVideo(video, t);

      fullCtx.drawImage(video, 0, 0, width, height);
      smallCtx.drawImage(video, 0, 0, smallSize, smallSize);
      const imgData = smallCtx.getImageData(0, 0, smallSize, smallSize);
      const { gray } = measureGraySharpness(imgData.data, smallSize);
      const dhash = computeDHash(gray, smallSize, smallSize);

      if (lastHash && frames.length >= 1 && hammingHex(dhash, lastHash) <= dupThreshold && i < sampleCount - 1) {
        continue;
      }

      const blob = await new Promise<Blob | null>((resolve) =>
        fullCanvas.toBlob((b) => resolve(b), 'image/jpeg', 0.92)
      );
      if (!blob) continue;

      lastHash = dhash;
      frames.push({
        index: frames.length + 1,
        totalTargets: sampleCount,
        timestampSec: Number(t.toFixed(2)),
        width,
        height,
        blob,
        previewUrl: URL.createObjectURL(blob),
      });
    }

    if (frames.length === 0) {
      throw new Error('Could not extract any valid frames from the uploaded video.');
    }

    return frames;
  } finally {
    URL.revokeObjectURL(videoUrl);
    video.removeAttribute('src');
    video.load();
  }
}
