import cv2
import numpy as np

from tacticalai.backboard_calibration import backboard_corners
from tacticalai.calibration import transform
from tacticalai.scene_camera import aggregate_cameras


def test_backboard_roi_recovers_perspective_corners_and_skips_flat_image():
    image = np.zeros((260, 360, 3), np.uint8)
    corners = np.array([[74, 67], [256, 93], [246, 221], [71, 194]], np.int32)
    bounds = [68, 66, 260, 227]
    cv2.polylines(image, [corners], True, (231, 231, 231), 3)
    cv2.line(image, (61, 137), (268, 137), (175, 175, 175), 2)
    measured = backboard_corners(image, bounds, expected=corners)
    assert measured is not None
    assert np.max(np.linalg.norm(measured-corners, axis=1)) < 6
    assert backboard_corners(np.zeros_like(image), bounds) is None


def test_floor_motion_carries_world_position_and_breaks_at_cut():
    initial = np.diag([.04, .04, 1.])
    shift = np.array([[1., 0., 12.], [0., 1., -7.], [0., 0., 1.]])
    matrices, support = aggregate_cameras([initial, None, None, None],
                                          [None, shift, shift, None], 960, 540, 4)
    xy = [(370., 355.)]
    np.testing.assert_allclose(transform(transform(xy, shift@shift), matrices[2]),
                               transform(xy, initial), atol=1e-5)
    assert support[2] == [0]
    assert matrices[3] is None
    assert support[3] == []
