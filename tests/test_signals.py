from veritas.signals import compression, frequency, temporal
from veritas.synthetic import (
    add_checkerboard_artifact, jpeg_roundtrip, make_jittery_sequence,
    make_natural_image, make_smooth_sequence,
)


def test_frequency_signal_clear_on_natural_image():
    result = frequency.evaluate(make_natural_image(seed=1))
    assert result["fired"] is False
    assert result["score"] < frequency.THRESHOLD


def test_frequency_signal_fires_on_checkerboard_artifact():
    base = make_natural_image(seed=1)
    manipulated = add_checkerboard_artifact(base, amplitude=6)
    result = frequency.evaluate(manipulated)
    assert result["fired"] is True
    assert result["score"] > frequency.THRESHOLD


def test_frequency_signal_scales_with_artifact_amplitude():
    base = make_natural_image(seed=1)
    weak = frequency.high_frequency_ratio(add_checkerboard_artifact(base, amplitude=4))
    strong = frequency.high_frequency_ratio(add_checkerboard_artifact(base, amplitude=20))
    assert strong > weak


def test_compression_signal_clear_on_uncompressed_image():
    result = compression.evaluate(make_natural_image(seed=2))
    assert result["fired"] is False


def test_compression_signal_fires_after_real_jpeg_roundtrip():
    base = make_natural_image(seed=2)
    compressed = jpeg_roundtrip(base, quality=85)
    result = compression.evaluate(compressed)
    assert result["fired"] is True


def test_temporal_signal_clear_on_smooth_sequence():
    base = make_natural_image(seed=3)
    result = temporal.evaluate(make_smooth_sequence(base, seed=3))
    assert result["fired"] is False
    assert result["score"] < temporal.THRESHOLD


def test_temporal_signal_fires_on_jittery_sequence():
    base = make_natural_image(seed=3)
    result = temporal.evaluate(make_jittery_sequence(base, seed=3))
    assert result["fired"] is True
    assert result["score"] > temporal.THRESHOLD


def test_temporal_signal_handles_too_few_frames_gracefully():
    base = make_natural_image(seed=3)
    result = temporal.evaluate([base, base])
    assert result["fired"] is False
    assert "Fewer than 3 frames" in result["description"]
