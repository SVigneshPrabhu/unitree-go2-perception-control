import math

from human_tracking.pid import ArucoFollower, MarkerObservation, PID, clamp, rate_limit


def test_clamp_and_rate_limit():
    assert clamp(2.0, 0.0, 1.0) == 1.0
    assert clamp(-2.0, -1.0, 1.0) == -1.0
    assert rate_limit(1.0, 0.0, 0.2) == 0.2
    assert rate_limit(-1.0, 0.0, 0.2) == -0.2
    assert rate_limit(0.1, 0.0, 0.2) == 0.1


def test_pid_terms():
    assert PID(2.0).update(0.5, 0.1) == 1.0
    assert PID(0.0, ki=1.0).update(2.0, 0.5) == 1.0
    pid = PID(0.0, kd=1.0)
    pid.update(1.0, 0.5)
    assert pid.update(2.0, 0.5) == 2.0


def test_follower_errors_use_configured_signs_and_deadband():
    follower = ArucoFollower()
    marker = MarkerObservation(lateral_m=0.20, forward_m=1.00, yaw_rad=0.10, stamp_s=0.0)
    forward, lateral, yaw = follower.errors(marker)
    assert math.isclose(forward, 0.40)
    assert math.isclose(lateral, -0.20)
    assert math.isclose(yaw, -0.10)

    centred = MarkerObservation(lateral_m=0.01, forward_m=0.61, yaw_rad=0.01, stamp_s=0.0)
    assert follower.errors(centred) == (0.0, 0.0, 0.0)


def test_follower_stops_publishing_for_stale_marker():
    follower = ArucoFollower()
    marker = MarkerObservation(lateral_m=0.0, forward_m=1.0, yaw_rad=0.0, stamp_s=10.0)
    assert follower.update(marker, 0.1, now_s=10.1) is not None
    assert follower.update(marker, 0.1, now_s=11.0) is None
    assert follower.update(None, 0.1, now_s=11.1) is None
