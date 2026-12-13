"""Measures each forensic signal's separation across many independent
synthetic trials with different random seeds -- the accuracy numbers
quoted in the README, not a single cherry-picked example.
"""
from . import synthetic
from .signals import compression, frequency, temporal

N_TRIALS = 15


def frequency_sweep(n_trials: int = N_TRIALS) -> dict:
    correct = 0
    for seed in range(n_trials):
        natural = synthetic.make_natural_image(seed=seed)
        manipulated = synthetic.add_checkerboard_artifact(natural, amplitude=6)
        if not frequency.evaluate(natural)["fired"] and frequency.evaluate(manipulated)["fired"]:
            correct += 1
    return {"signal": "frequency_artifact", "trials": n_trials, "correct": correct,
            "accuracy": round(correct / n_trials, 2)}


def compression_sweep(n_trials: int = N_TRIALS) -> dict:
    correct = 0
    for seed in range(n_trials):
        natural = synthetic.make_natural_image(seed=seed)
        compressed = synthetic.jpeg_roundtrip(natural, quality=85)
        if not compression.evaluate(natural)["fired"] and compression.evaluate(compressed)["fired"]:
            correct += 1
    return {"signal": "compression_artifact", "trials": n_trials, "correct": correct,
            "accuracy": round(correct / n_trials, 2)}


def temporal_sweep(n_trials: int = N_TRIALS) -> dict:
    correct = 0
    for seed in range(n_trials):
        base = synthetic.make_natural_image(seed=seed)
        smooth = synthetic.make_smooth_sequence(base, seed=seed)
        jittery = synthetic.make_jittery_sequence(base, seed=seed)
        if not temporal.evaluate(smooth)["fired"] and temporal.evaluate(jittery)["fired"]:
            correct += 1
    return {"signal": "temporal_jitter", "trials": n_trials, "correct": correct,
            "accuracy": round(correct / n_trials, 2)}


def full_sweep(n_trials: int = N_TRIALS) -> dict:
    return {
        "frequency": frequency_sweep(n_trials),
        "compression": compression_sweep(n_trials),
        "temporal": temporal_sweep(n_trials),
    }
