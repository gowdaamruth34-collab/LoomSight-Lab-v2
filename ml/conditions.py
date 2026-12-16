"""
LoomSight Lab — Controlled Varying Image Condition Transformations
Used for condition-aware training augmentation and reproducible independent condition stress-testing.
"""

import math
from typing import Callable, Dict
import cv2
import numpy as np
from PIL import Image


def _to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def apply_low_brightness(img: Image.Image, factor: float = 0.42) -> Image.Image:
    bgr = _to_bgr(img).astype(np.float32) * factor
    return _to_pil(np.clip(bgr, 0, 255).astype(np.uint8))


def apply_high_brightness(img: Image.Image, gain: float = 1.45, bias: float = 35.0) -> Image.Image:
    bgr = _to_bgr(img).astype(np.float32) * gain + bias
    return _to_pil(np.clip(bgr, 0, 255).astype(np.uint8))


def apply_uneven_illumination(img: Image.Image, strength: float = 0.55) -> Image.Image:
    bgr = _to_bgr(img).astype(np.float32)
    h, w, _ = bgr.shape
    x = np.linspace(-1.0, 1.0, w)[None, :]
    y = np.linspace(-1.0, 1.0, h)[:, None]
    grad = 1.0 - strength * (0.65 * x + 0.35 * y + 0.5) / 1.5
    grad = np.clip(grad, 0.25, 1.25)[:, :, None]
    return _to_pil(np.clip(bgr * grad, 0, 255).astype(np.uint8))


def apply_shadow_cast(img: Image.Image) -> Image.Image:
    bgr = _to_bgr(img).astype(np.float32)
    h, w, _ = bgr.shape
    yy, xx = np.ogrid[:h, :w]
    mask = ((xx / max(1, w)) * 0.7 + (yy / max(1, h)) * 0.6) > 0.65
    shadow = np.ones((h, w, 1), dtype=np.float32)
    shadow[mask] = 0.45
    shadow = cv2.GaussianBlur(shadow, (31, 31), 12)[:, :, None]
    return _to_pil(np.clip(bgr * shadow, 0, 255).astype(np.uint8))


def apply_gaussian_blur(img: Image.Image, kernel_size: int = 7) -> Image.Image:
    bgr = _to_bgr(img)
    blurred = cv2.GaussianBlur(bgr, (kernel_size, kernel_size), 1.8)
    return _to_pil(blurred)


def apply_motion_blur(img: Image.Image, length: int = 9) -> Image.Image:
    bgr = _to_bgr(img)
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = np.ones(length, dtype=np.float32) / length
    blurred = cv2.filter2D(bgr, -1, kernel)
    return _to_pil(blurred)


def apply_sensor_noise(img: Image.Image, sigma: float = 18.0, seed: int = 42) -> Image.Image:
    rng = np.random.default_rng(seed)
    bgr = _to_bgr(img).astype(np.float32)
    noise = rng.normal(0.0, sigma, bgr.shape).astype(np.float32)
    return _to_pil(np.clip(bgr + noise, 0, 255).astype(np.uint8))


def apply_distance_scale(img: Image.Image, crop_ratio: float = 0.78) -> Image.Image:
    w, h = img.size
    cw, ch = int(w * crop_ratio), int(h * crop_ratio)
    left = (w - cw) // 2
    top = (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.Resampling.BILINEAR)


def apply_orientation_rotate(img: Image.Image, angle: float = 18.0) -> Image.Image:
    return img.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False)


def apply_low_resolution(img: Image.Image, downscale: float = 0.45) -> Image.Image:
    w, h = img.size
    small = img.resize((max(32, int(w * downscale)), max(32, int(h * downscale))), Image.Resampling.BILINEAR)
    return small.resize((w, h), Image.Resampling.BILINEAR)


CONDITION_TRANSFORMS: Dict[str, Callable[[Image.Image], Image.Image]] = {
    "Low Brightness": apply_low_brightness,
    "High Brightness": apply_high_brightness,
    "Uneven Illumination": apply_uneven_illumination,
    "Shadows": apply_shadow_cast,
    "Defocus Blur": apply_gaussian_blur,
    "Motion Blur": apply_motion_blur,
    "Sensor Noise": apply_sensor_noise,
    "Camera Distance": apply_distance_scale,
    "Fabric Orientation": apply_orientation_rotate,
    "Low Resolution": apply_low_resolution,
}
