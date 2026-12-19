"""RealSense + YOLOv8 person detection feeding the tested tracker."""

from __future__ import annotations

import time

from .depth import estimate_depth
from .tracker import HumanTracker


def run(model_path: str = "yolov8n.pt", *, show: bool = True) -> None:
    import cv2
    import numpy as np
    import pyrealsense2 as rs
    from ultralytics import YOLO

    model = YOLO(model_path)
    tracker = HumanTracker(max_missed_frames=15)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    previous_time = time.monotonic()

    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color = np.asanyarray(color_frame.get_data())
            depth_m = np.asanyarray(depth_frame.get_data()).astype(float) * depth_scale
            result = model(color, classes=[0], max_det=1, verbose=False)[0]

            centre = None
            depth = None
            bbox = None
            if len(result.boxes):
                box = result.boxes[0]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                bbox = (x1, y1, x2, y2)
                centre = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                depth = estimate_depth(depth_m.tolist(), bbox).median_m

            now = time.monotonic()
            state = tracker.update(now - previous_time, centre, depth)
            previous_time = now

            if show:
                image = result.plot()
                if bbox is not None:
                    cv2.rectangle(image, bbox[:2], bbox[2:], (0, 255, 0), 2)
                if state.initialised:
                    label = f"track ({state.x:.0f}, {state.y:.0f})"
                    if state.depth_m is not None:
                        label += f"  {state.depth_m:.2f} m"
                    if state.coasting:
                        label += f"  coasting {state.missed_frames}"
                    cv2.putText(image, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                cv2.imshow("Unitree person tracking", image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        if show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
