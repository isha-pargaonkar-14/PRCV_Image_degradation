"""
Frame subsampling shared by the dynamic-scene loaders (Sintel, TUM).

    evenly_spaced_indices : same rule data/realx3d.py:load_sequence uses inline (kept identical;
                            tests/test_subsample.py checks parity against realx3d.load_sequence)
    contiguous_window     : a run of frames at a fixed stride, for long videos (TUM)
    warn_if_short         : warn when a sequence ends up with fewer than MIN_FRAMES frames

Usage:
    from data.subsample import evenly_spaced_indices, contiguous_window, warn_if_short
"""
import warnings
from typing import Optional

import numpy as np

MIN_FRAMES = 20


def evenly_spaced_indices(n: int, max_frames: Optional[int]) -> np.ndarray:
    """(K,) int indices into a length-n sequence: all of them, or max_frames spread evenly (first and
    last included). Mirrors data/realx3d.py:load_sequence exactly."""
    if max_frames is not None and n > max_frames:
        return np.linspace(0, n - 1, max_frames).round().astype(int)
    return np.arange(n)


def contiguous_window(n: int, num_frames: Optional[int] = 30, stride: int = 1, start: int = 0) -> np.ndarray:
    """(K,) int indices start, start+stride, ... - up to num_frames of them (None = to the end)."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if not 0 <= start < max(n, 1):
        raise ValueError(f"start={start} outside a sequence of {n} frames")
    idx = np.arange(start, n, stride)
    return idx if num_frames is None else idx[:num_frames]


def warn_if_short(n_frames: int, name: str, min_frames: int = MIN_FRAMES) -> bool:
    """Warn (and return True) if a sequence has fewer than min_frames frames after subsampling."""
    if n_frames < min_frames:
        warnings.warn(f"{name}: only {n_frames} frames after subsampling (< {min_frames})", stacklevel=2)
        return True
    return False
