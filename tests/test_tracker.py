import math

import pytest

from human_tracking.synthetic import synthetic_sequence
from human_tracking.tracker import HumanTracker


def test_tracker_initialises_from_first_detection():
    tracker = HumanTracker()
    state = tracker.update(1 / 30, (100.0, 120.0), 2.5)
    assert state.initialised
    assert (state.x, state.y, state.depth_m) == (100.0, 120.0, 2.5)
    assert not state.coasting


def test_tracker_coasts_through_dropout_and_recovers():
    tracker = HumanTracker(max_missed_frames=20)
    fps = 30.0
    states = []
    for frame in synthetic_sequence(fps=fps):
        states.append(tracker.update(1 / fps, frame.detected_centre, frame.measured_depth_m))

    dropout_states = states[40:52]
    assert all(state.initialised and state.coasting for state in dropout_states)
    assert dropout_states[-1].missed_frames == 12
    assert states[52].missed_frames == 0

    errors = [
        math.hypot(state.x - frame.true_centre[0], state.y - frame.true_centre[1])
        for state, frame in zip(states, synthetic_sequence(fps=fps))
        if state.initialised
    ]
    assert math.sqrt(sum(e * e for e in errors) / len(errors)) < 12.0


def test_tracker_drops_stale_track_after_max_misses():
    tracker = HumanTracker(max_missed_frames=3)
    tracker.update(0.1, (10.0, 10.0), 1.0)
    for _ in range(3):
        state = tracker.update(0.1, None)
        assert state.initialised
    state = tracker.update(0.1, None)
    assert not state.initialised


def test_tracker_rejects_non_positive_dt():
    tracker = HumanTracker()
    with pytest.raises(ValueError):
        tracker.update(0.0, (0.0, 0.0))
