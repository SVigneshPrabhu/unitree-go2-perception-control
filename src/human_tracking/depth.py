"""Robust depth estimation inside a person bounding box.

A RealSense depth frame contains holes (zero / invalid pixels), background
pixels near the box edges, and occasional outliers.  The original practical
compared centre-point, mean and median depth.  This module keeps all three
visible, but uses the median of valid in-box depths as the measurement that
is passed to the tracker because it is the least sensitive to holes and
background leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, median
from typing import Iterable, Sequence


@dataclass(frozen=True)
class DepthEstimate:
    centre_m: float | None
    mean_m: float | None
    median_m: float | None
    valid_pixels: int
    total_pixels: int

    @property
    def valid_ratio(self) -> float:
        return self.valid_pixels / self.total_pixels if self.total_pixels else 0.0


def _valid_depths(values: Iterable[float], min_m: float, max_m: float) -> list[float]:
    return [float(v) for v in values if min_m <= float(v) <= max_m]


def estimate_depth(
    depth_rows: Sequence[Sequence[float]],
    bbox: tuple[int, int, int, int],
    *,
    min_m: float = 0.2,
    max_m: float = 10.0,
    shrink_ratio: float = 0.15,
) -> DepthEstimate:
    """Estimate person distance from a depth image region.

    Args:
        depth_rows: Depth image as rows of metres. Invalid pixels may be 0.
        bbox: ``(x_min, y_min, x_max, y_max)`` in pixels, x_max/y_max exclusive.
        shrink_ratio: Fraction trimmed from each side before sampling. This
            reduces background pixels at the silhouette edge.
    """
    if not depth_rows or not depth_rows[0]:
        return DepthEstimate(None, None, None, 0, 0)

    height = len(depth_rows)
    width = len(depth_rows[0])
    x_min, y_min, x_max, y_max = bbox
    x_min = max(0, min(width, x_min))
    x_max = max(0, min(width, x_max))
    y_min = max(0, min(height, y_min))
    y_max = max(0, min(height, y_max))
    if x_max <= x_min or y_max <= y_min:
        return DepthEstimate(None, None, None, 0, 0)

    trim_x = int((x_max - x_min) * shrink_ratio)
    trim_y = int((y_max - y_min) * shrink_ratio)
    sample_x_min, sample_x_max = x_min + trim_x, x_max - trim_x
    sample_y_min, sample_y_max = y_min + trim_y, y_max - trim_y
    if sample_x_max <= sample_x_min or sample_y_max <= sample_y_min:
        sample_x_min, sample_x_max, sample_y_min, sample_y_max = x_min, x_max, y_min, y_max

    values: list[float] = []
    total = 0
    for y in range(sample_y_min, sample_y_max):
        row = depth_rows[y]
        for x in range(sample_x_min, sample_x_max):
            total += 1
            value = float(row[x])
            if min_m <= value <= max_m:
                values.append(value)

    centre_x = (x_min + x_max - 1) // 2
    centre_y = (y_min + y_max - 1) // 2
    centre = float(depth_rows[centre_y][centre_x])
    centre_m = centre if min_m <= centre <= max_m else None

    if not values:
        return DepthEstimate(centre_m, None, None, 0, total)
    return DepthEstimate(
        centre_m=centre_m,
        mean_m=mean(values),
        median_m=median(values),
        valid_pixels=len(values),
        total_pixels=total,
    )
