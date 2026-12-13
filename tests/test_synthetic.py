import numpy as np

from veritas.synthetic import (
    add_checkerboard_artifact, jpeg_roundtrip, make_jittery_sequence,
    make_natural_image, make_smooth_sequence,
)


def test_natural_image_shape_and_range():
    img = make_natural_image(size=128)
    assert img.shape == (128, 128)
    assert img.dtype == np.uint8


def test_natural_image_is_deterministic_per_seed():
    assert np.array_equal(make_natural_image(seed=5), make_natural_image(seed=5))
    assert not np.array_equal(make_natural_image(seed=5), make_natural_image(seed=6))


def test_checkerboard_artifact_changes_the_image():
    base = make_natural_image()
    altered = add_checkerboard_artifact(base, amplitude=10)
    assert not np.array_equal(base, altered)
    assert altered.shape == base.shape


def test_jpeg_roundtrip_is_lossy():
    base = make_natural_image()
    compressed = jpeg_roundtrip(base, quality=50)
    assert compressed.shape == base.shape
    assert not np.array_equal(base, compressed)


def test_smooth_and_jittery_sequences_have_requested_length():
    base = make_natural_image()
    assert len(make_smooth_sequence(base, n=8)) == 8
    assert len(make_jittery_sequence(base, n=8)) == 8
