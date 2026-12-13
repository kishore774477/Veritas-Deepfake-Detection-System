"""Built-in synthetic test data -- deliberately, per the plan card: no
bundled real deepfake dataset, and no real photos of real people at
all, anywhere in this project. Every "demo case" below is generated
procedurally: a smooth, low-frequency random field standing in for a
natural camera image, with specific, named artifacts added on top of
it to simulate the forensic signatures each signal is built to catch.
"""
import io

import cv2
import numpy as np
from PIL import Image


def make_natural_image(size: int = 256, seed: int = 1) -> np.ndarray:
    """A smooth, low-frequency random field: concentrated low-frequency
    energy and no blocking/quantization structure, standing in for an
    unprocessed camera image without using any real photograph."""
    rng = np.random.default_rng(seed)
    small = rng.normal(128, 40, (size // 8, size // 8)).astype(np.float32)
    img = cv2.resize(small, (size, size), interpolation=cv2.INTER_CUBIC)
    img = cv2.GaussianBlur(img, (0, 0), sigmaX=2.0)
    return np.clip(img, 0, 255).astype(np.uint8)


def add_checkerboard_artifact(image: np.ndarray, amplitude: float = 10.0) -> np.ndarray:
    """A single-pixel-period checkerboard at the Nyquist frequency --
    the classic artifact transposed-convolution upsampling leaves in
    GAN/diffusion output."""
    size = image.shape[0]
    xx, yy = np.meshgrid(np.arange(size), np.arange(size))
    pattern = amplitude * (((xx + yy) % 2) * 2 - 1)
    out = image.astype(np.float32) + pattern
    return np.clip(out, 0, 255).astype(np.uint8)


def jpeg_roundtrip(image: np.ndarray, quality: int) -> np.ndarray:
    """A REAL JPEG compress/decompress cycle via Pillow's own codec --
    not a simulated approximation of compression artifacts."""
    pil = Image.fromarray(image)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("L"))


def make_smooth_sequence(base: np.ndarray, n: int = 12, shift_per_frame: float = 1.5,
                          noise_sigma: float = 2.0, seed: int = 1) -> list:
    """Simulates a smoothly panning real camera: a constant per-frame
    translation plus small sensor-noise-like jitter."""
    rng = np.random.default_rng(seed)
    h, w = base.shape
    frames = []
    for i in range(n):
        m = np.float32([[1, 0, shift_per_frame * i], [0, 1, 0]])
        shifted = cv2.warpAffine(base, m, (w, h), borderMode=cv2.BORDER_REFLECT)
        noisy = shifted.astype(np.float32) + rng.normal(0, noise_sigma, shifted.shape)
        frames.append(np.clip(noisy, 0, 255).astype(np.uint8))
    return frames


def make_jittery_sequence(base: np.ndarray, n: int = 12, jitter_sigma: float = 15.0, seed: int = 1) -> list:
    """Simulates per-frame-independent generation: the whole frame is
    re-perturbed independently each time, with no temporal relationship
    between consecutive frames -- the flicker many deepfake pipelines
    exhibit because each frame is synthesized with no memory of the last."""
    rng = np.random.default_rng(seed)
    frames = []
    for _ in range(n):
        frame = base.astype(np.float32) + rng.normal(0, jitter_sigma, base.shape)
        frames.append(np.clip(frame, 0, 255).astype(np.uint8))
    return frames
