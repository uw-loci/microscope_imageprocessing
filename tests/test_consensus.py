"""Consensus background: debris that moves between positions drops out, fixed dust stays."""

import numpy as np
import pytest

from microscope_imageprocessing.correction import (
    clip_offsets,
    consensus_background,
    find_outliers,
    grid_offsets,
    scale_to_exposure,
)


def _field(rng, shape=(64, 64), level=3000.0):
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    shading = level * (1.0 - 0.15 * (((xx - 32) ** 2 + (yy - 32) ** 2) / 32.0**2))
    return shading + rng.normal(0, 10, shape)


def _frames(n, debris=True, dust=True):
    rng = np.random.default_rng(1)
    frames = []
    for i in range(n):
        f = _field(rng)
        if dust:
            f[10:14, 10:14] *= 0.5  # on the sensor: same place in every frame
        if debris:
            r, c = 20 + 6 * i, 40 - 5 * i  # on the slide: somewhere else each time
            f[r : r + 5, c : c + 5] *= 0.3
        frames.append(np.clip(f, 0, 65535).astype(np.uint16))
    return frames


def test_debris_that_moves_drops_out_and_fixed_dust_stays():
    frames = _frames(5)
    result = consensus_background(frames)
    clean = consensus_background(_frames(5, debris=False)).image.astype(float)
    img = result.image.astype(float)
    assert result.image.dtype == np.uint16
    # where frame 0 had debris, the consensus matches a debris-free consensus within noise
    assert np.max(np.abs(img[20:25, 40:45] - clean[20:25, 40:45])) < 60
    # the sensor dust is kept
    assert img[11, 11] < 0.6 * img[30, 30]


def test_a_single_frame_is_refused():
    with pytest.raises(ValueError):
        consensus_background(_frames(1))


def test_a_frame_on_tissue_is_found_as_an_outlier():
    frames = _frames(5, debris=False)
    frames[3] = (frames[3].astype(float) * 0.6).astype(
        np.uint16
    )  # a tissue edge, everywhere darker
    result = consensus_background(frames)
    assert find_outliers(result.deviations) == [3]
    assert find_outliers(consensus_background(_frames(5)).deviations) == []


def test_sigma_clip_needs_seven_frames():
    assert consensus_background(_frames(5), method="sigma_clip").method == "median"
    assert consensus_background(_frames(7), method="sigma_clip").method == "sigma_clip"


def test_exposure_scaling_keeps_the_dark_level():
    f = np.full((4, 4), 1100, dtype=np.uint16)
    out = scale_to_exposure(f, exposure_ms=20.0, reference_ms=10.0, offset=100.0)
    assert out.dtype == np.uint16 and int(out[0, 0]) == 600


def test_grid_and_limits():
    assert grid_offsets(1, 500) == [(0.0, 0.0)]
    five = grid_offsets(5, 500)
    assert five[0] == (0.0, 0.0) and len(five) == 5 and (500.0, 0.0) in five
    assert len(grid_offsets(9, 500)) == 9
    kept = clip_offsets(
        five, (0.0, 0.0), {"x_min": -100, "x_max": 1000, "y_min": -1000, "y_max": 1000}
    )
    assert (-500.0, 0.0) not in kept and (0.0, 0.0) in kept and len(kept) == 4
