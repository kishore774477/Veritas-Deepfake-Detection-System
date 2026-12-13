"""Runs every applicable forensic signal and reports a confidence score
plus the specific signals that fired -- the plan card's own point: "not
just a real/fake label." Confidence is deliberately just the fraction
of signals that fired, not a trained/calibrated probability; see the
README for why that's an honest choice rather than a shortcut.
"""
from .signals import compression, frequency, temporal


def analyze_image(image) -> dict:
    signals = [frequency.evaluate(image), compression.evaluate(image)]
    return _build_report(signals)


def analyze_video(frames: list) -> dict:
    signals = [
        frequency.evaluate(frames[0]),
        compression.evaluate(frames[0]),
        temporal.evaluate(frames),
    ]
    return _build_report(signals)


def _build_report(signals: list) -> dict:
    fired = [s for s in signals if s["fired"]]
    confidence = round(len(fired) / len(signals), 2) if signals else 0.0
    verdict = "likely manipulated" if fired else "no forensic signals fired"
    return {"signals": signals, "fired_signals": [s["name"] for s in fired],
            "confidence": confidence, "verdict": verdict}
