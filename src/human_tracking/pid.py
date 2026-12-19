"""PID control for following an ArUco marker with a Unitree Go2."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class MarkerObservation:
    lateral_m: float
    forward_m: float
    yaw_rad: float
    stamp_s: float


@dataclass(frozen=True)
class FollowerConfig:
    target_distance_m: float = 0.60
    target_lateral_m: float = 0.0
    target_yaw_rad: float = 0.0
    max_linear_speed: float = 2.5
    max_lateral_speed: float = 1.0
    max_angular_speed: float = 0.80
    max_linear_step: float = 0.20
    max_lateral_step: float = 0.20
    max_angular_step: float = 1.50
    distance_deadband_m: float = 0.03
    lateral_deadband_m: float = 0.03
    yaw_deadband_rad: float = math.radians(3.0)
    marker_timeout_s: float = 0.50
    lateral_sign: float = -1.0
    yaw_sign: float = -1.0


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def rate_limit(new_value: float, old_value: float, max_step: float) -> float:
    return old_value + clamp(new_value - old_value, -max_step, max_step)


class PID:
    def __init__(self, kp: float, ki: float = 0.0, kd: float = 0.0) -> None:
        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral = 0.0
        self.previous_error: float | None = None

    def reset(self) -> None:
        self.integral = 0.0
        self.previous_error = None

    def update(self, error: float, dt: float) -> float:
        if dt <= 0.0:
            return 0.0
        self.integral += error * dt
        derivative = 0.0 if self.previous_error is None else (error - self.previous_error) / dt
        self.previous_error = error
        return self.kp * error + self.ki * self.integral + self.kd * derivative


class ArucoFollower:
    """Three-axis PID follower: forward, lateral and yaw.

    Gains are the tuned values from the Go2 practical. A missing or stale
    marker returns ``None`` so the ROS 2 layer publishes no velocity command.
    """

    def __init__(self, config: FollowerConfig | None = None, *, moving: bool = True) -> None:
        self.config = config or FollowerConfig()
        if moving:
            self.forward_pid = PID(1.25, kd=0.06)
            self.lateral_pid = PID(0.90, kd=0.06)
            self.yaw_pid = PID(1.20, kd=0.08)
        else:
            self.forward_pid = PID(2.00)
            self.lateral_pid = PID(0.70, kd=0.05)
            self.yaw_pid = PID(0.45, kd=0.05)
        self.previous = (0.0, 0.0, 0.0)

    def reset(self) -> None:
        self.forward_pid.reset()
        self.lateral_pid.reset()
        self.yaw_pid.reset()
        self.previous = (0.0, 0.0, 0.0)

    def errors(self, marker: MarkerObservation) -> tuple[float, float, float]:
        cfg = self.config
        forward = marker.forward_m - cfg.target_distance_m
        lateral = (marker.lateral_m - cfg.target_lateral_m) * cfg.lateral_sign
        yaw = (marker.yaw_rad - cfg.target_yaw_rad) * cfg.yaw_sign
        if abs(forward) < cfg.distance_deadband_m:
            forward = 0.0
        if abs(lateral) < cfg.lateral_deadband_m:
            lateral = 0.0
        if abs(yaw) < cfg.yaw_deadband_rad:
            yaw = 0.0
        return forward, lateral, yaw

    def update(
        self,
        marker: MarkerObservation | None,
        dt: float,
        *,
        now_s: float | None = None,
    ) -> tuple[float, float, float] | None:
        now = time.monotonic() if now_s is None else now_s
        if marker is None or now - marker.stamp_s > self.config.marker_timeout_s:
            self.reset()
            return None

        forward_error, lateral_error, yaw_error = self.errors(marker)
        linear_x = self.forward_pid.update(forward_error, dt)
        linear_y = self.lateral_pid.update(lateral_error, dt)
        angular_z = self.yaw_pid.update(yaw_error, dt)

        if abs(lateral_error) > self.config.lateral_deadband_m or abs(yaw_error) > self.config.yaw_deadband_rad:
            linear_x *= 0.5

        cfg = self.config
        command = (
            rate_limit(clamp(linear_x, -cfg.max_linear_speed, cfg.max_linear_speed), self.previous[0], cfg.max_linear_step),
            rate_limit(clamp(linear_y, -cfg.max_lateral_speed, cfg.max_lateral_speed), self.previous[1], cfg.max_lateral_step),
            rate_limit(clamp(angular_z, -cfg.max_angular_speed, cfg.max_angular_speed), self.previous[2], cfg.max_angular_step),
        )
        self.previous = command
        return command
