import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tacticalai.calibration_cli import video_info
from tacticalai.export import sha256, write_json
from tacticalai.scene_bundle_cli import SCHEMA_VERSION, export_bundle


def _make_video(path: Path, frames: int = 3, width: int = 64, height: int = 48, fps: float = 25.0):
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height)
    )
    assert writer.isOpened()
    for idx in range(frames):
        frame = np.full((height, width, 3), idx * 40, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return video_info(path)


def _make_fusion_run(root: Path, video: Path, info: dict, *, manual_labels_used: bool = False):
    clip = root / video.stem
    clip.mkdir(parents=True)
    h_mat = [[0.2, 0.0, 4.0], [0.0, 0.2, 3.0], [0.0, 0.0, 1.0]]
    rows = []
    for idx in range(info['frames']):
        row = dict(
            frame_idx=idx,
            timestamp_s=idx / info['fps'],
            image_to_court_h=h_mat,
            calibration=dict(
                method='automatic_kalicalib_unverified',
                shot=1,
                evidence=dict(
                    correspondences=20,
                    inliers=18,
                    raw_fit_rmse_960_px=5.0,
                    camera=dict(camera_rmse_px=4.5, intrinsic=np.eye(3).tolist()),
                ),
            ),
            tracks=[
                dict(
                    track_id=3,
                    player_id='clip:S1-T3',
                    identity_segment_id='clip:S1-T3',
                    bbox_xyxy=[10.0, 12.0, 24.0, 40.0],
                    det_confidence=0.91,
                    silhouette_xy=[[10.0, 12.0], [24.0, 12.0], [24.0, 40.0]],
                    silhouette_confidence=0.88,
                    court_region='inside',
                    court_xy_m=[10.0 + idx * 0.2, 7.5],
                    minimap_xy_m=[10.0 + idx * 0.2, 7.5],
                    minimap_xy_raw_m=[10.0 + idx * 0.2, 7.4],
                    footpoint_image_xy=[17.0, 40.0],
                    foot_contact_visibility='visible',
                    position_source='smoothed',
                    role='player',
                    role_source='automatic_clip',
                    role_reason='margin_ok',
                    role_margin=0.14,
                    team_id='B',
                    team_reason='nearest_centroid',
                    team_margin_lab=12.5,
                )
            ],
            ball_temporal=dict(
                x=18.0 + idx,
                y=20.0,
                state='detected',
                conf=0.8,
                segment_id=1,
                position_source='sam3_native_measurement',
            ),
            ball_display_trail_xy=[[18.0, 20.0]],
            ball_minimap_estimate=dict(
                xy_m=[10.0 + idx * 0.2, 7.5], source='estimated_handler_floor_position'
            ),
            basket_hardware=[
                dict(kind='hoop', track_id=50, confidence=0.72, bbox_xyxy=[40.0, 10.0, 52.0, 18.0])
            ],
            possession=dict(
                status='estimated_control' if idx == 0 else 'estimated_control_continuity',
                controller_track_id=3,
                controller_person_id='clip:S1-T3',
                controller_identity_segment_id='clip:S1-T3',
                controller_role='player',
                score=0.52,
                reason='wrist_and_temporal_support',
                evidence_source='current_measurement_window',
                support_measurements=3,
            ),
            player_pose_evidence=(
                dict(
                    frame_idx=idx,
                    timestamp_s=idx / info['fps'],
                    roi_xyxy=[0, 0, 40, 48],
                    poses=[dict(track_id=3, keypoints_xy_conf=[[17.0, 20.0, 0.9]] * 17)],
                )
                if idx == 1
                else None
            ),
        )
        rows.append(row)

    frames_path = clip / 'frames.jsonl'
    frames_path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')

    pass_events = dict(
        configuration=dict(endpoint_hold_s=0.35),
        events=[
            dict(
                event_id='pass-0001',
                source_player_id='clip:S1-T3',
                target_player_id='clip:S1-T4',
                release_frame=0,
                receive_frame=1,
                start_xy_m=[10.0, 7.5],
                end_xy_m=[12.0, 6.0],
                drawable=True,
                same_scene=True,
                true_airborne_trajectory_known=False,
            )
        ],
    )
    shot_events = dict(
        configuration=dict(maximum_holder_age_s=1.25),
        events=[
            dict(
                event_id='shot-0001',
                contact_frame=2,
                release_frame=1,
                contact_kind='hoop',
                shooter_track_id=3,
                made=None,
                true_airborne_trajectory_known=False,
            )
        ],
    )
    pass_path = clip / 'pass_events.json'
    shot_path = clip / 'shot_events.json'
    write_json(pass_path, pass_events)
    write_json(shot_path, shot_events)

    write_json(
        clip / 'metadata.json',
        dict(
            status='complete',
            video=info,
            counts=dict(pass_events=1, shot_contact_candidates=1),
            processing_s=1.25,
            artifacts_sha256={
                'frames.jsonl': sha256(frames_path),
                'pass_events.json': sha256(pass_path),
                'shot_events.json': sha256(shot_path),
            },
        ),
    )
    write_json(
        root / 'experiment.json',
        dict(
            status='complete',
            automatic_only=not manual_labels_used,
            manual_labels_used=manual_labels_used,
            offline_processing=True,
            limitations=['Synthetic test limitation'],
        ),
    )
    return frames_path


def _make_jersey_run(root: Path, video: Path, info: dict, fusion_frames: Path):
    clip = root / video.stem
    crops_dir = clip / 'crops'
    crops_dir.mkdir(parents=True)
    crop_path = crops_dir / '0002-000001.jpg'
    cv2.imwrite(str(crop_path), np.full((20, 16, 3), 180, dtype=np.uint8))

    rows = [json.loads(line) for line in fusion_frames.read_text(encoding='utf-8').splitlines()]
    for row in rows:
        for track in row['tracks']:
            track.update(
                jersey_number='9',
                jersey_number_source='rapidocr',
                jersey_player_id='jersey:clip:9:2',
                jersey_segment=2,
                jersey_status='confirmed',
            )
    j_frames = clip / 'frames.jsonl'
    j_frames.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')

    evidence = dict(
        segments=[
            dict(
                segment=2,
                track_id=3,
                identity_segment_id='clip:S1-T3',
                source_player_id='clip:S1-T3',
                start_frame=0,
                end_frame=2,
                observed_frames=3,
                jersey_number='9',
                source_team_id='B',
                uniform_lab=[80.0, -10.0, 50.0],
                observed_team_id='B',
                jersey_player_id='jersey:clip:9:2',
                status='confirmed',
                support_frames={'9': [1]},
            ),
            dict(
                segment=3,
                track_id=8,
                identity_segment_id='clip:S1-T8',
                source_player_id='clip:S1-T8',
                start_frame=0,
                end_frame=2,
                observed_frames=2,
                jersey_number=None,
                source_team_id='A',
                uniform_lab=None,
                observed_team_id=None,
                jersey_player_id=None,
                status='unread',
                support_frames={},
            ),
        ],
        samples={
            '2': [
                dict(
                    frame_idx=1,
                    timestamp_s=1 / info['fps'],
                    crop='crops/0002-000001.jpg',
                    crop_sha256=sha256(crop_path),
                    crop_box_xyxy=[10, 12, 24, 30],
                    crop_quality=120.0,
                    torso_lab=[80.0, -10.0, 50.0],
                    detections=[dict(text='9', score=0.92, polygon=[])],
                    read=dict(number='9', score=0.92),
                )
            ]
        },
    )
    ev_path = clip / 'jersey_evidence.json'
    write_json(ev_path, evidence)
    write_json(
        clip / 'metadata.json',
        dict(
            status='complete',
            video=info,
            source=dict(frames_sha256=sha256(fusion_frames)),
            counts=dict(segments=2, sampled_crops=1, jersey_player_ids=1),
            artifacts_sha256={
                'frames.jsonl': sha256(j_frames),
                'jersey_evidence.json': sha256(ev_path),
            },
        ),
    )
    write_json(
        root / 'experiment.json',
        dict(status='complete', automatic_only=True, manual_labels_used=False),
    )


def test_export_bundle_writes_verified_decoupled_files(tmp_path):
    video = tmp_path / 'sample.mp4'
    info = _make_video(video)
    fusion_root = tmp_path / 'fusion'
    fusion_frames = _make_fusion_run(fusion_root, video, info)
    jersey_root = tmp_path / 'jerseys'
    _make_jersey_run(jersey_root, video, info, fusion_frames)

    out = tmp_path / 'bundle'
    export_bundle(fusion_root, video, out, 'Sample clip', jersey_run=jersey_root)

    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['schema_version'] == SCHEMA_VERSION
    assert manifest['automatic_only'] is True
    assert manifest['manual_labels_used'] is False
    assert manifest['limitations'] == ['Synthetic test limitation']
    for name, entry in manifest['files'].items():
        path = out / entry['path']
        assert path.is_file()
        assert sha256(path) == entry['sha256']

    scene = json.loads((out / 'scene.json').read_text(encoding='utf-8'))
    assert len(scene['frames']) == 3
    f0 = scene['frames'][0]
    assert f0['tracks'][0]['label'] == '#9'
    assert f0['tracks'][0]['key'] == 'jersey:clip:9:2'
    assert f0['tracks'][0]['det_confidence'] == pytest.approx(0.91)
    assert f0['broadcast']['boxes'][0]['jersey_number'] == '9'
    assert f0['possession']['status'] == 'estimated_control'

    events = json.loads((out / 'events.json').read_text(encoding='utf-8'))
    assert [e['event_id'] for e in events['timeline']] == ['pass-0001', 'shot-0001']
    assert events['shots']['events'][0]['made'] is None

    jerseys = json.loads((out / 'jerseys.json').read_text(encoding='utf-8'))
    assert jerseys['available'] is True
    assert len(jerseys['segments']) == 2
    assert jerseys['segments'][0]['uniform_rgb'] is not None
    assert (out / jerseys['segments'][0]['samples'][0]['crop']).is_file()

    calibration = json.loads((out / 'calibration.json').read_text(encoding='utf-8'))
    assert len(calibration['frames']) == 3
    assert calibration['frames'][0]['inliers'] == 18

    poses = json.loads((out / 'poses.json').read_text(encoding='utf-8'))
    assert len(poses['frames']) == 1
    assert poses['frames'][0]['frame_idx'] == 1

    with pytest.raises(FileExistsError):
        export_bundle(fusion_root, video, out, 'Duplicate')


def test_export_bundle_rejects_manual_labels_and_tampered_events(tmp_path):
    video = tmp_path / 'sample.mp4'
    info = _make_video(video)

    manual_root = tmp_path / 'manual'
    _make_fusion_run(manual_root, video, info, manual_labels_used=True)
    with pytest.raises(ValueError, match='automatic'):
        export_bundle(manual_root, video, tmp_path / 'out-manual', 'Manual')

    tampered_root = tmp_path / 'tampered'
    _make_fusion_run(tampered_root, video, info)
    (tampered_root / 'sample' / 'shot_events.json').write_text('{"events": []}', encoding='utf-8')
    with pytest.raises(ValueError, match='shot_events.json'):
        export_bundle(tampered_root, video, tmp_path / 'out-tampered', 'Tampered')
