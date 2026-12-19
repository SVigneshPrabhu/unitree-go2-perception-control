"""Constant-velocity Kalman tracker for one person.

State is ``[x, y, vx, vy]`` in image pixels and pixels/second.  Depth is
tracked as a separate one-dimensional constant-velocity filter in metres.
Keeping the filters small and explicit makes the behaviour easy to test:
when YOLO misses a frame, the tracker predicts forward and reports that the
track is coasting instead of pretending a measurement arrived.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrackState:
    x: float
    y: float
    vx: float
    vy: float
    depth_m: float | None
    depth_velocity_m_s: float
    missed_frames: int
    initialised: bool

    @property
    def coasting(self) -> bool:
        return self.initialised and self.missed_frames > 0


class _Kalman1D:
    """Position/velocity Kalman filter with white-noise acceleration."""

    def __init__(self, position: float, measurement_variance: float, process_noise: float):
        self.position = position
        self.velocity = 0.0
        self.p00 = measurement_variance
        self.p01 = 0.0
        self.p11 = 1.0
        self.measurement_variance = measurement_variance
        self.process_noise = process_noise

    def predict(self, dt: float) -> None:
        self.position += self.velocity * dt
        # P = F P F^T + Q, F = [[1, dt], [0, 1]]
        p00 = self.p00 + 2.0 * dt * self.p01 + dt * dt * self.p11
        p01 = self.p01 + dt * self.p11
        p11 = self.p11
        q = self.process_noise
        self.p00 = p00 + q * dt**4 / 4.0
        self.p01 = p01 + q * dt**3 / 2.0
        self.p11 = p11 + q * dt * dt

    def update(self, measurement: float) -> None:
        innovation = measurement - self.position
        s = self.p00 + self.measurement_variance
        k0 = self.p00 / s
        k1 = self.p01 / s
        self.position += k0 * innovation
        self.velocity += k1 * innovation
        p00 = (1.0 - k0) * self.p00
        p01 = (1.0 - k0) * self.p01
        p11 = self.p11 - k1 * self.p01
        self.p00, self.p01, self.p11 = p00, p01, p11


class HumanTracker:
    def __init__(
        self,
        *,
        pixel_measurement_variance: float = 9.0,
        depth_measurement_variance: float = 0.01,
        pixel_process_noise: float = 20000.0,
        depth_process_noise: float = 0.05,
        max_missed_frames: int = 15,
    ) -> None:
        self.pixel_measurement_variance = pixel_measurement_variance
        self.depth_measurement_variance = depth_measurement_variance
        self.pixel_process_noise = pixel_process_noise
        self.depth_process_noise = depth_process_noise
        self.max_missed_frames = max_missed_frames
        self._x: _Kalman1D | None = None
        self._y: _Kalman1D | None = None
        self._depth: _Kalman1D | None = None
        self._missed = 0

    @property
    def initialised(self) -> bool:
        return self._x is not None and self._y is not None

    def reset(self) -> None:
        self._x = self._y = self._depth = None
        self._missed = 0

    def update(
        self,
        dt: float,
        centre: tuple[float, float] | None,
        depth_m: float | None = None,
    ) -> TrackState:
        """Advance one frame.

        ``centre=None`` represents a missed detector frame.  After
        ``max_missed_frames`` consecutive misses the track is dropped, so a
        stale prediction cannot follow the robot forever.
        """
        if dt <= 0:
            raise ValueError("dt must be positive")

        if not self.initialised:
            if centre is None:
                return TrackState(0.0, 0.0, 0.0, 0.0, None, 0.0, 0, False)
            self._x = _Kalman1D(centre[0], self.pixel_measurement_variance, self.pixel_process_noise)
            self._y = _Kalman1D(centre[1], self.pixel_measurement_variance, self.pixel_process_noise)
            if depth_m is not None:
                self._depth = _Kalman1D(depth_m, self.depth_measurement_variance, self.depth_process_noise)
            self._missed = 0
            return self._state()

        assert self._x is not None and self._y is not None
        self._x.predict(dt)
        self._y.predict(dt)
        if self._depth is not None:
            self._depth.predict(dt)

        if centre is None:
            self._missed += 1
            if self._missed > self.max_missed_frames:
                self.reset()
                return TrackState(0.0, 0.0, 0.0, 0.0, None, 0.0, self._missed, False)
            return self._state()

        self._missed = 0
        self._x.update(centre[0])
        self._y.update(centre[1])
        if depth_m is not None:
            if self._depth is None:
                self._depth = _Kalman1D(depth_m, self.depth_measurement_variance, self.depth_process_noise)
            else:
                self._depth.update(depth_m)
        return self._state()

    def _state(self) -> TrackState:
        assert self._x is not None and self._y is not None
        return TrackState(
            x=self._x.position,
            y=self._y.position,
            vx=self._x.velocity,
            vy=self._y.velocity,
            depth_m=self._depth.position if self._depth else None,
            depth_velocity_m_s=self._depth.velocity if self._depth else 0.0,
            missed_frames=self._missed,
            initialised=True,
        )
