"""Run the tracker on synthetic detections and print tracking error."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from human_tracking.synthetic import synthetic_sequence
from human_tracking.tracker import HumanTracker


def main() -> None:
    fps = 30.0
    tracker = HumanTracker(max_missed_frames=20)
    squared_error = 0.0
    depth_error = 0.0
    counted = 0

    for frame in synthetic_sequence(fps=fps):
        state = tracker.update(1.0 / fps, frame.detected_centre, frame.measured_depth_m)
        if state.initialised:
            squared_error += (state.x - frame.true_centre[0]) ** 2 + (state.y - frame.true_centre[1]) ** 2
            if state.depth_m is not None:
                depth_error += abs(state.depth_m - frame.true_depth_m)
            counted += 1
        if frame.detected_centre is None and state.initialised:
            print(
                f"t={frame.time_s:4.2f}s  dropout  predicted=({state.x:6.1f}, {state.y:6.1f}) "
                f"depth={state.depth_m:.2f} m  missed={state.missed_frames}"
            )

    print(f"frames tracked: {counted}")
    print(f"centre RMSE: {math.sqrt(squared_error / counted):.2f} px")
    print(f"mean absolute depth error: {depth_error / counted:.3f} m")


if __name__ == "__main__":
    main()
