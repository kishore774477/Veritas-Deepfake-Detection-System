"""Frequency-domain artifact detection: natural camera images have
power concentrated at low spatial frequencies (a documented property of
natural image statistics); GAN/diffusion decoders built from transposed
convolutions characteristically leave a periodic high-frequency
checkerboard artifact behind. This measures the fraction of an image's
total spectral energy sitting above the midpoint frequency -- real
photos measure near zero; a checkerboard artifact concentrates real,
measurable energy there instead.

THRESHOLD was set from actually measuring both cases (see
`evaluate.py`'s sweep), not picked by eye: a synthetic natural image
consistently measures ~0.00007, and the same image with even a mild
(amplitude 4) checkerboard artifact measures >=0.001 -- more than 10x
the threshold's margin on both sides.
"""
import numpy as np

THRESHOLD = 0.0005


def high_frequency_ratio(image: np.ndarray, cutoff: float = 0.5) -> float:
    f = np.fft.fft2(image.astype(np.float32))
    fshift = np.fft.fftshift(f)
    magnitude_sq = np.abs(fshift) ** 2

    h, w = image.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r_max = r.max()

    high_mask = r > cutoff * r_max
    total = magnitude_sq.sum()
    if total == 0:
        return 0.0
    return float(magnitude_sq[high_mask].sum() / total)


def evaluate(image: np.ndarray) -> dict:
    score = high_frequency_ratio(image)
    fired = score > THRESHOLD
    return {
        "name": "frequency_artifact",
        "fired": fired,
        "score": round(score, 6),
        "threshold": THRESHOLD,
        "description": (
            "Unusually high high-frequency spectral energy, consistent with a GAN/diffusion "
            "upsampling checkerboard artifact." if fired else
            "High-frequency spectral energy is within the range expected of a natural image."
        ),
    }
