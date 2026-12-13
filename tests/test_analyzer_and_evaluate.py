from veritas.analyzer import analyze_image, analyze_video
from veritas.evaluate import compression_sweep, frequency_sweep, full_sweep, temporal_sweep
from veritas.synthetic import (
    add_checkerboard_artifact, make_jittery_sequence, make_natural_image, make_smooth_sequence,
)


def test_analyze_image_clean_case():
    report = analyze_image(make_natural_image(seed=10))
    assert report["verdict"] == "no forensic signals fired"
    assert report["confidence"] == 0.0
    assert report["fired_signals"] == []


def test_analyze_image_manipulated_case():
    base = make_natural_image(seed=10)
    report = analyze_image(add_checkerboard_artifact(base, amplitude=6))
    assert report["verdict"] == "likely manipulated"
    assert "frequency_artifact" in report["fired_signals"]
    assert report["confidence"] > 0


def test_analyze_video_includes_all_three_signals():
    base = make_natural_image(seed=11)
    report = analyze_video(make_smooth_sequence(base, seed=11))
    names = {s["name"] for s in report["signals"]}
    assert names == {"frequency_artifact", "compression_artifact", "temporal_jitter"}


def test_analyze_video_flags_jittery_sequence():
    base = make_natural_image(seed=11)
    report = analyze_video(make_jittery_sequence(base, seed=11))
    assert "temporal_jitter" in report["fired_signals"]


def test_frequency_sweep_perfect_on_15_trials():
    result = frequency_sweep(n_trials=15)
    assert result["accuracy"] == 1.0


def test_compression_sweep_perfect_on_15_trials():
    result = compression_sweep(n_trials=15)
    assert result["accuracy"] == 1.0


def test_temporal_sweep_perfect_on_15_trials():
    result = temporal_sweep(n_trials=15)
    assert result["accuracy"] == 1.0


def test_full_sweep_shape():
    result = full_sweep(n_trials=5)
    assert set(result) == {"frequency", "compression", "temporal"}
