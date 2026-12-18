"""Sampling rules shared by the bake and the embedded playback module."""

import numpy as np

TIME_TOL = 1e-6


def sample_times(start, end, steps, extra=""):
    if start > end or steps < 1 or steps > 16:
        raise ValueError("Invalid frame range or sample count")
    offsets = set(i / steps for i in range(steps))
    for token in extra.replace(",", " ").split():
        value = float(token)
        if not 0 <= value < 1:
            raise ValueError("Extra times are fractional offsets in [0, 1)")
        offsets.add(value)
    offsets = sorted(offsets)
    if np.min(np.diff(offsets + [1.0])) <= 2 * TIME_TOL:
        raise ValueError("Sample times too close together")
    return np.array([i + u for i in range(start, end) for u in offsets] + [float(end)])


def sample_index(times, t):
    i = int(np.searchsorted(times, t - TIME_TOL))
    if i < len(times) and abs(times[i] - t) <= TIME_TOL:
        return i
    return None


def interpolate_positions(a, b, fraction):
    return (
        (1.0 - float(fraction)) * a.astype("d") + float(fraction) * b.astype("d")
    ).astype("f")


def velocities(positions, times, fps):
    if len(times) == 1:
        return np.zeros_like(positions)
    return np.gradient(positions, np.asarray(times) / fps, axis=0).astype("f")
