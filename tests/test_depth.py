from human_tracking.depth import estimate_depth


def test_median_depth_ignores_holes_and_background_outliers():
    depth = [[0.0] * 20 for _ in range(20)]
    for y in range(4, 16):
        for x in range(4, 16):
            depth[y][x] = 2.0
    depth[9][9] = 0.0       # RealSense hole at the centre
    depth[6][6] = 8.0         # background outlier inside the box
    depth[6][7] = 0.05        # invalid near value

    estimate = estimate_depth(depth, (2, 2, 18, 18))

    assert estimate.centre_m is None
    assert estimate.median_m == 2.0
    assert estimate.mean_m > 2.0
    assert 0.0 < estimate.valid_ratio < 1.0


def test_depth_estimate_handles_empty_and_clipped_boxes():
    assert estimate_depth([], (0, 0, 10, 10)).median_m is None
    depth = [[1.5, 1.5], [1.5, 1.5]]
    assert estimate_depth(depth, (-5, -5, 1, 1)).median_m == 1.5
    assert estimate_depth(depth, (5, 5, 6, 6)).median_m is None
