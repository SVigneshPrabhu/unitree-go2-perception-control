"""Deterministic synthetic person trajectory for demos and tests."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class SyntheticFrame:
    time_s: float
    true_centre: tuple[float, float]
    detected_centre: tuple[float, float] | None
    true_depth_m: float
    measured_depth_m: float | None


def synthetic_sequence(
    *,
    frames: int = 90,
    fps: float = 30.0,
    dropout_start: int = 40,
    dropout_frames: int = 12,
    seed: int = 7,
) -> list[SyntheticFrame]:
    """A person walks across the image and towards the camera.

    Detection noise is Gaussian.  A contiguous dropout simulates YOLO losing
    the person behind an occlusion; the tracker must coast through it.
    """
    rng = random.Random(seed)
    sequence: list[SyntheticFrame] = []
    for i in range(frames):
        t = i / fps
        x = 180.0 + 95.0 * t
        y = 250.0 + 18.0 * math.sin(2.0 * t)
        depth = max(0.8, 3.4 - 0.55 * t)
        detected = None
        measured_depth = None
        if not (dropout_start <= i < dropout_start + dropout_frames):
            detected = (x + rng.gauss(0.0, 3.0), y + rng.gauss(0.0, 3.0))
            measured_depth = depth + rng.gauss(0.0, 0.04)
        sequence.append(SyntheticFrame(t, (x, y), detected, depth, measured_depth))
    return sequence
