import numpy as np

from tacticalai.minimap_3d import (
    STAGE, SUBJECT, CourtRenderer, Track, camera_at, camera_view_on_court,
    floor_point, replay_frame,
)


def test_camera_view_clips_to_court_and_distinguishes_missing_calibration():
    matrix = np.array([[1, 0, -5], [0, 1, 4], [0, 0, 1]])
    view = camera_view_on_court(matrix, 21, 21)
    assert set(view) == {(0, 4), (15, 4), (15, 15), (0, 15)}
    assert camera_view_on_court(-matrix, 21, 21) == view
    matrix[0, 2] = 40
    assert camera_view_on_court(matrix, 21, 21) == ()
    assert camera_view_on_court(np.zeros((3, 3)), 21, 21) is None


def test_camera_view_handles_a_horizon_inside_the_source_image():
    matrix = [[1, 0, 0], [0, 8, -39], [0, 1, -5]]
    view = np.array(camera_view_on_court(matrix, 21, 21))
    assert len(view) >= 3
    assert (view[:, 1] > 8).all()
    pixel_rays = np.column_stack((view, np.ones(len(view)))) @ np.linalg.inv(matrix).T
    pixels = pixel_rays[:, :2] / pixel_rays[:, 2:]
    assert ((pixels >= -1e-9) & (pixels <= 20+1e-9)).all()


def test_court_and_hoops_stay_framed_during_orbit():
    for progress in np.linspace(0, 1, 101):
        camera, _ = camera_at(progress)
        bounds = camera.project(SUBJECT)
        assert (bounds >= [24, 54]).all()
        assert (bounds <= [STAGE[2]-24, STAGE[3]-18]).all()

    overhead, elevation = camera_at(.5)
    assert elevation == 90
    origin, baseline = overhead.project([(0, 0, 0), (28, 0, 0)])
    assert origin[0] < baseline[0]
    assert origin[1] == baseline[1]


def test_scene_keeps_near_and_far_sidelines_in_2d_minimap_order():
    camera, _ = camera_at(.5)
    far = Track('far', 'T1', (12, 1), None, None)
    near = Track('near', 'T2', (12, 14), None, None)
    assert camera.project(floor_point(far.scene_xy))[1] < camera.project(floor_point(near.scene_xy))[1]


def test_replay_uses_map_positions_and_leaves_missing_tracks_unknown():
    visible = dict(track_id=7, identity_segment_id='S1-T7', team_id='A',
                   court_region='inside', court_xy_m=[4, 3], minimap_xy_m=[4, 4],
                   footpoint_image_xy=[50, 60])
    row = dict(image_to_court_h=np.eye(3), calibration={'shot': 1},
               tracks=[visible, dict(visible, track_id=8, minimap_xy_m=None)],
               possession=dict(status='estimated_control', controller_identity_segment_id='S1-T7'))
    frame = replay_frame(row)
    assert len(frame.tracks) == 1
    assert frame.controller is frame.tracks[0]
    assert frame.controller.xy == (4, 4)

    renderer = CourtRenderer('Replay', 640, 360, 25)
    renderer.update_trails(frame)
    renderer.update_trails(frame)
    assert len(renderer.trails['S1-T7']) == 2

    missing = replay_frame(dict(row, image_to_court_h=None))
    assert missing.tracks == ()
    assert missing.controller is None
    renderer.update_trails(missing)
    renderer.update_trails(frame)
    assert list(renderer.trails['S1-T7']) == [(4, 11)]

    next_shot = replay_frame(dict(row, calibration={'shot': 2}))
    renderer.update_trails(next_shot)
    assert list(renderer.trails['S1-T7']) == [(4, 11)]
