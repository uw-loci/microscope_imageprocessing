"""Consensus background: one background image from frames taken at several nearby positions.

A background taken at a single spot on a slide carries any dust, bubble or fiber in that field
into every tile it corrects. Taking the same background at several nearby positions and keeping
each pixel's median removes debris that moves with the slide (it sits at a different place in each
frame), while anything fixed to the optics or the sensor stays (it is in every frame, and in every
tile too, so it belongs in the background).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

#: Below this many frames a sigma-clipped mean is not used; the median is the consensus.
MIN_FRAMES_FOR_SIGMA_CLIP = 7

#: A frame whose deviation is more than this many times the typical deviation is an outlier.
OUTLIER_FACTOR = 3.0


@dataclass(frozen=True)
class ConsensusResult:
    """The consensus image and how far each input frame was from it.

    Attributes:
        image: the consensus, same shape and dtype as the inputs.
        deviations: per input frame, the median absolute difference from the consensus divided
            by the consensus median (a fraction; 0.01 means 1 percent of the background level).
        method: "median" or "sigma_clip".
    """

    image: np.ndarray
    deviations: List[float]
    method: str


def consensus_background(frames: Sequence[np.ndarray], method: str = "median") -> ConsensusResult:
    """Combines frames of one background (one angle or channel) into a consensus image.

    Args:
        frames: two or more images of the same shape (2-D, or 3-D with color last).
        method: "median" (default), or "sigma_clip" for a mean that ignores values more than
            3 standard deviations from the per-pixel median; sigma_clip needs at least
            MIN_FRAMES_FOR_SIGMA_CLIP frames and falls back to the median below that.

    Returns:
        ConsensusResult with the consensus in the input dtype.

    Raises:
        ValueError: fewer than two frames, or frames of different shapes.
    """
    if len(frames) < 2:
        raise ValueError(f"A consensus needs at least 2 frames, got {len(frames)}")
    shape = frames[0].shape
    for i, f in enumerate(frames):
        if f.shape != shape:
            raise ValueError(f"Frame {i} has shape {f.shape}, frame 0 has {shape}")
    dtype = frames[0].dtype
    stack = np.stack([np.asarray(f, dtype=np.float64) for f in frames], axis=0)
    median = np.median(stack, axis=0)
    used = "median"
    combined = median
    if method == "sigma_clip" and len(frames) >= MIN_FRAMES_FOR_SIGMA_CLIP:
        std = np.std(stack, axis=0)
        keep = np.abs(stack - median[None]) <= 3.0 * np.maximum(std[None], 1e-12)
        counts = keep.sum(axis=0)
        sums = np.where(keep, stack, 0.0).sum(axis=0)
        combined = np.where(counts > 0, sums / np.maximum(counts, 1), median)
        used = "sigma_clip"
    elif method not in ("median", "sigma_clip"):
        raise ValueError(f"Unknown consensus method {method!r}")
    level = float(np.median(combined)) or 1.0
    deviations = [float(np.median(np.abs(s - combined)) / abs(level)) for s in stack]
    return ConsensusResult(image=_to_dtype(combined, dtype), deviations=deviations, method=used)


def find_outliers(
    deviations: Sequence[float], factor: float = OUTLIER_FACTOR, floor: float = 0.005
) -> List[int]:
    """Indices of frames that disagree with the consensus much more than the others.

    A frame is an outlier when its deviation exceeds both ``floor`` (as a fraction of the
    background level) and ``factor`` times the median deviation of the other frames. Used to
    drop a position that landed on a tissue edge or the label rather than on clear glass.

    Args:
        deviations: ConsensusResult.deviations.
        factor: how many times the typical deviation counts as an outlier.
        floor: deviations below this are never outliers, however small the others are.

    Returns:
        The outlier indices, in order; empty when none.
    """
    out = []
    for i, d in enumerate(deviations):
        others = [x for j, x in enumerate(deviations) if j != i]
        if not others:
            continue
        typical = float(np.median(others))
        if d > floor and d > factor * max(typical, 1e-12):
            out.append(i)
    return out


def scale_to_exposure(
    frame: np.ndarray, exposure_ms: float, reference_ms: float, offset: float = 0.0
) -> np.ndarray:
    """A frame rescaled to the brightness it would have had at the reference exposure.

    ``(frame - offset) * reference_ms / exposure_ms + offset``, in the frame's dtype, so frames
    taken at slightly different exposures can be combined.

    Args:
        frame: the image.
        exposure_ms: the exposure it was taken at.
        reference_ms: the exposure to scale to.
        offset: the camera's dark level, which does not scale with exposure; 0 when unknown.

    Returns:
        The rescaled frame (the input itself when the exposures are equal).
    """
    if not exposure_ms or not reference_ms or exposure_ms == reference_ms:
        return frame
    scaled = (np.asarray(frame, dtype=np.float64) - offset) * (reference_ms / exposure_ms) + offset
    return _to_dtype(scaled, frame.dtype)


def _to_dtype(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(values), info.min, info.max).astype(dtype)
    return values.astype(dtype)


def grid_offsets(positions: int, spacing_um: float) -> List[tuple]:
    """Stage offsets (dx, dy) in um for a consensus collection around the operator's spot.

    The operator's spot (0, 0) comes first. 5 positions are the spot and its four neighbors at
    one spacing; 9 positions are a 3 x 3 grid; other counts take the first N of the 3 x 3 grid in
    the order center, edges, corners, then the 5 x 5 ring.

    Args:
        positions: how many positions, 1 or more.
        spacing_um: the distance between neighboring positions.

    Returns:
        A list of (dx, dy) tuples, the first being (0.0, 0.0).
    """
    if positions < 1:
        raise ValueError("positions must be at least 1")
    s = float(spacing_um)
    ring = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]
    ring += [(i, j) for i in range(-2, 3) for j in range(-2, 3) if max(abs(i), abs(j)) == 2]
    if positions > len(ring):
        raise ValueError(f"At most {len(ring)} positions are supported")
    return [(i * s, j * s) for i, j in ring[:positions]]


def clip_offsets(
    offsets: Sequence[tuple],
    start_xy: tuple,
    limits: Optional[dict],
) -> List[tuple]:
    """The offsets whose positions stay inside the stage limits.

    Args:
        offsets: from grid_offsets.
        start_xy: the operator's stage position (x, y) in um.
        limits: {"x_min", "x_max", "y_min", "y_max"} in um, or None for no limits.

    Returns:
        The offsets that land inside the limits, in order; (0, 0) always stays.
    """
    if not limits:
        return list(offsets)
    kept = []
    for dx, dy in offsets:
        x, y = start_xy[0] + dx, start_xy[1] + dy
        inside = limits.get("x_min", -np.inf) <= x <= limits.get("x_max", np.inf) and limits.get(
            "y_min", -np.inf
        ) <= y <= limits.get("y_max", np.inf)
        if inside or (dx == 0 and dy == 0):
            kept.append((dx, dy))
    return kept
