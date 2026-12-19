# Unitree Go2 perception and control

![Vignesh with the Unitree Go2 and RealSense camera in the lab](docs/go2-lab.svg)

![Kalman tracking through a detection dropout](docs/tracking-demo.svg)

**In one line:** a Unitree Go2 quadruped follows an ArUco marker with
three-axis PID control, and tracks a person with YOLOv8 + RealSense depth +
a Kalman filter that coasts through occlusions.

| Evidence | Result |
|---|---|
| Automated tests | 10 passing (PID, depth estimation, Kalman tracking) |
| Synthetic occlusion demo | 12 missed frames, centre RMSE 4.06 px |
| Depth tracking | mean absolute error 0.009 m on the synthetic sequence |
| Hardware | Go2 / RealSense practical code, cleaned into adapters + tested core |

Cleaned-up code from two Unitree Go2 quadruped practicals:

1. **ArUco marker following** — three-axis PID control of forward, lateral
   and yaw motion from a marker pose.
2. **Person detection and tracking** — YOLOv8 person detection on a
   RealSense colour stream, depth-based distance estimation, and Kalman
   tracking through short occlusions.

The original work was done in tutorial notebooks. This repository keeps the
implemented controller and tracking logic, removes the tutorial prompts and
step-by-step comments, and separates the hardware adapters from the tested
core. It is not presented as code written entirely from scratch: the ROS 2
and camera scaffolding came from the practical setup.

## Layout

```text
src/human_tracking/
  pid.py             PID, marker errors, speed/rate limits, Go2 follower
  depth.py           centre / mean / median person-distance estimation
  tracker.py         constant-velocity Kalman tracker with dropout coasting
  ros2_node.py       /aruco_pose PoseStamped -> /cmd_vel Twist adapter
  realsense_yolo.py  RealSense + YOLOv8 person-tracking adapter
  synthetic.py       deterministic trajectory for the hardware-free demo
examples/
  run_synthetic_demo.py
tests/
  test_pid.py, test_depth.py, test_tracker.py
```

## ArUco following

The marker pose is converted to forward distance, lateral offset and yaw.
Separate PID controllers drive `linear.x`, `linear.y` and `angular.z`,
with:

- a 0.60 m target distance, so the robot does not drive into the marker;
- deadbands of 3 cm / 3 cm / 3 degrees to avoid jitter at the target;
- speed clamps and per-step rate limits for smooth commands;
- reduced forward speed while lateral or yaw error is large;
- no velocity command when the marker is missing or older than 0.5 s.

Tuned gains from the practical are kept in `ArucoFollower`: fixed-marker
gains `(2.00, 0.70, 0.45)` and moving-marker gains `(1.25, 0.90, 1.20)`,
with small derivative terms on the lateral/yaw axes.

Practical observation: lateral motion worked best. With too little yaw
gain, forward/lateral drift could move the marker out of view and lose
detection.

## Person detection, depth and tracking

YOLOv8 (`yolov8n.pt`, person class only, best detection) provides the
bounding box. Distance is estimated from the aligned RealSense depth frame
using centre, mean and median values inside the box; the median is passed
to the tracker because depth holes and background pixels at the box edge
affect it least.

The Kalman tracker estimates image position, velocity and depth. When the
detector misses a frame, it predicts forward and reports the track as
coasting; after a configurable number of missed frames the stale track is
dropped instead of being followed indefinitely.

## Run the hardware-free parts

```bash
python examples/run_synthetic_demo.py
python -m pytest -q
```

The synthetic demo walks a person across the image and towards the camera,
adds detection noise and a 12-frame occlusion, and reports tracking error.
The core and demo need no third-party packages; `pytest` is only for tests.

## Run on hardware

ROS 2 ArUco follower (requires `rclpy` and `geometry_msgs`):

```bash
PYTHONPATH=src python -m human_tracking.ros2_node
```

RealSense + YOLO person tracking (requires `pyrealsense2`, `ultralytics`
and `opencv-python`):

```bash
PYTHONPATH=src python -m human_tracking.realsense_yolo
```

Keep the Go2 in a clear area, start with small speed limits, and be ready
to stop the robot from its controller.

## Cleanup notes

Compared with the notebooks, this version removes tutorial/TODO comments,
converts raw RealSense depth values to metres using the sensor depth scale,
applies the configured yaw sign consistently, fixes the rate-limiter
direction calculation, uses absolute lateral/yaw error for the forward-speed
reduction, and returns a plain three-axis command tuple. The hardware
adapters were cleaned from the notebook code but were not re-run on a Go2
or RealSense while preparing this repository; the PID, depth and tracker
core is covered by the automated tests above.

## Limitations

- Single marker / single person; no multi-target association.
- Image-plane tracking only; no camera calibration or 3D transform yet.
- Synthetic noise does not reproduce RealSense holes, motion blur, lighting
  changes or quadruped gait vibration.
- No safety-rated obstacle avoidance or following controller is included.
