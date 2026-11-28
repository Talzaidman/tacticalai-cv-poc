"""Benchmark backboard-assisted floor calibration using a saved automatic run."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from .backboard_calibration import refine_with_backboard
from .calibration import project_track, transform
from .calibration_cli import video_info
from .court import landmarks
from .export import sha256, write_json
from .scene_camera import aggregate_cameras, exclude_obstructions, floor_mask, track_floor
from .temporal_projection import smooth_minimap_positions


COURT = dict(length_m=28., width_m=15., key_depth_m=5.8, key_width_m=4.9)


def read_source(source, video, info):
    manifest = json.loads((source/'experiment.json').read_text(encoding='utf8'))
    if (manifest.get('status'), manifest.get('automatic_only'), manifest.get('manual_labels_used')
            ) != ('complete', True, False):
        raise ValueError('Use a completed automatic run')
    folder = source/video.stem
    metadata = json.loads((folder/'metadata.json').read_text(encoding='utf8'))
    path = folder/'frames.jsonl'
    digest = sha256(path)
    if (metadata.get('status') != 'complete' or metadata.get('video') != info
            or metadata.get('artifacts_sha256', {}).get('frames.jsonl') != digest):
        raise ValueError('Source video or frame cache does not match run metadata')
    with path.open(encoding='utf8') as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != info['frames'] or any(
            row['frame_idx'] != i or abs(row['timestamp_s']-i/info['fps']) > 1e-6
            for i, row in enumerate(rows)):
        raise ValueError('Cached frames do not match the source timeline')
    return rows, digest


def estimate(rows, video, scale):
    cap = cv2.VideoCapture(str(video))
    previous, previous_mask = None, None
    original, floor, hybrid, quality, motion, correspondences, cuts = [], [], [], [], [], [], []
    try:
        for i, row in enumerate(rows):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Cannot decode frame {i}')
            raw = row.get('image_to_court_h')
            h = np.asarray(raw) if raw is not None else None
            original.append(h)
            key = row['calibration'].get('method') == 'automatic_kalicalib_unverified' and h is not None
            floor.append(h if key else None)
            adjusted, evidence = (refine_with_backboard(image, row['calibration'], h,
                                                         row.get('basket_hardware', []), COURT)
                                  if key else (None, {'reason': 'not_camera_keyframe'}))
            hybrid.append(adjusted if adjusted is not None else floor[-1])
            quality.append(evidence)
            cut = (i == 0 or row.get('ball_camera_cut_reset', False) or
                   row['calibration'].get('shot') != rows[i-1]['calibration'].get('shot'))
            cuts.append(cut)
            small = cv2.cvtColor(cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2GRAY)
            boxes = [np.asarray(track['bbox_xyxy']) /
                     np.tile((scale[0, 0], scale[1, 1]), 2) for track in row['tracks']]
            change, before, after = (None, None, None)
            mask = floor_mask(small.shape, h@scale if h is not None else None, boxes, COURT)
            if not cut:
                if h is None:
                    neighborhood = cv2.dilate(previous_mask, np.ones((31, 31), np.uint8))
                    mask = exclude_obstructions(neighborhood, boxes)
                change, before, after = track_floor(previous, small, previous_mask, mask)
                if h is None:
                    mask[:] = 0
                    if change is not None:
                        mask = cv2.warpPerspective(previous_mask, change, (960, 540),
                                                   flags=cv2.INTER_NEAREST)
                        exclude_obstructions(mask, boxes)
            motion.append(change)
            correspondences.append((before, after))
            previous, previous_mask = small, mask
            if (i+1) % 200 == 0:
                print(f'Processed {i+1}/{len(rows)} camera frames', flush=True)
    finally:
        cap.release()
    return original, floor, hybrid, quality, motion, correspondences, cuts


def calibration_metrics(variants, flow_points, checks, scale):
    known = landmarks(COURT)
    inverse_scale = np.linalg.inv(scale)
    metrics = {}
    for name, camera in variants.items():
        shifts = []
        for i, (a, b) in enumerate(flow_points):
            if a is None or camera[i-1] is None or camera[i] is None:
                continue
            drift = np.linalg.norm(transform(a, camera[i-1])-transform(b, camera[i]), axis=1)
            if np.isfinite(drift).all():
                shifts.append(float(np.median(drift)))
        errors = []
        for sample in checks:
            i = sample['frame']
            for item in sample['checks']:
                h = camera[i]
                if h is None:
                    continue
                image = transform([item['draft_click_source_px']], inverse_scale)
                point = transform(image, h)[0]
                if np.isfinite(point).all():
                    errors.append(dict(frame=i, landmark=item['landmark'], error_m=float(
                        np.linalg.norm(point-known[item['landmark']]))))
        metrics[name] = dict(camera_frames=sum(h is not None for h in camera),
                             temporal_floor_shift_m=summary(shifts), checks=errors,
                             landmark_error_m=summary([e['error_m'] for e in errors]))
    return metrics


def summary(values):
    return (dict(n=len(values), median=float(np.median(values)),
                 p90=float(np.percentile(values, 90)), maximum=float(max(values)))
            if values else None)


def refine_people_projection(rows, video, info, hardware_frames):
    """Prepare final people projections before fusion consumes floor positions."""
    inputs = [dict(row, basket_hardware=hardware or [])
              for row, hardware in zip(rows, hardware_frames, strict=True)]
    scale = np.diag([info['width']/960, info['height']/540, 1.])
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(2)
        original, _, joint, board, motion, _, cuts = estimate(inputs, video, scale)
    finally:
        cv2.setNumThreads(threads)
    radius = max(1, round(.33*info['fps']))
    cameras, support = aggregate_cameras(
        [h@scale if h is not None else None for h in joint], motion, 960, 540, radius)
    inverse_scale = np.linalg.inv(scale)
    output, audit = [], []
    for i, (row, camera) in enumerate(zip(rows, cameras, strict=True)):
        board_keys = [j for j in support[i] if board[j]['reason'] is None]
        audit.append(dict(frame_idx=i, board_observation=board[i], support_frames=support[i],
                          board_support_frames=board_keys, floor_flow_available=motion[i] is not None,
                          calibrated=camera is not None))
        if camera is None:
            output.append(dict(row, tracks=[dict(track) for track in row['tracks']]))
            continue
        h = camera@inverse_scale
        method = 'floor_backboard_flow_unverified' if board_keys else 'floor_flow_consensus_unverified'
        quality = dict(method=method, shot=row['calibration'].get('shot'),
                       support_frames=support[i], board_support_frames=board_keys,
                       offline_future_frames_used=True, accuracy_metrics=None)
        tracks = [project_track(track, h, quality, COURT, (info['width'], info['height']))
                  for track in row['tracks']]
        output.append(dict(row, tracks=tracks, calibration=quality, image_to_court_h=h.tolist(),
                           upstream_floor_camera=dict(calibration=row['calibration'],
                               image_to_court_h=original[i].tolist() if original[i] is not None else None)))
    if any(item['calibrated'] for item in audit):
        smooth_minimap_positions(output, info['fps'], cuts)
    return output, dict(method='offline_backboard_and_floor_flow', window_frames=radius,
                        frames_refined=sum(item['calibrated'] for item in audit),
                        frames_with_board_support=sum(bool(item['board_support_frames']) for item in audit),
                        accepted_board_keyframes=sum(item['board_observation']['reason'] is None
                                                     for item in audit),
                        frames=audit)


def run(source, video, output, checks_path=None, window=.33, export_variant='floor_backboard_flow'):
    info = video_info(video)
    rows, digest = read_source(source, video, info)
    pixel_scale = np.diag([info['width']/960, info['height']/540, 1.])
    checks = []
    if checks_path:
        evidence = json.loads(checks_path.read_text(encoding='utf8'))
        checks = [item for item in evidence['clips'] if
                  sha256(Path(item['source_frames'])) == digest]
        if not checks:
            raise ValueError('Validation landmarks do not match this frame cache')
    output.mkdir(parents=True, exist_ok=False)
    folder = output/video.stem
    folder.mkdir()
    cv2.setNumThreads(2)
    original, floor, hybrid, board, motion, flow_points, cuts = estimate(rows, video, pixel_scale)
    radius = max(1, round(window*info['fps']))

    def scaled(items):
        return [h@pixel_scale if h is not None else None for h in items]

    floor_smoothed, support_floor = aggregate_cameras(scaled(floor), motion, 960, 540, radius)
    joint_smoothed, support_joint = aggregate_cameras(scaled(hybrid), motion, 960, 540, radius)
    variants = dict(saved=scaled(original), floor_flow=floor_smoothed,
                    floor_backboard_flow=joint_smoothed)
    metrics = calibration_metrics(variants, flow_points, checks, pixel_scale)
    support = support_floor if export_variant == 'floor_flow' else support_joint
    inverse_scale = np.linalg.inv(pixel_scale)
    reprojected = []
    with (folder/'camera.jsonl').open('w', encoding='utf8') as stream:
        for i, row in enumerate(rows):
            candidate = variants[export_variant][i]
            h = candidate@inverse_scale if candidate is not None else None
            board_keys = ([key for key in support[i] if board[key]['reason'] is None]
                          if export_variant == 'floor_backboard_flow' else [])
            method = ('floor_backboard_flow_unverified' if board_keys else
                      'floor_flow_consensus_unverified' if h is not None else 'unavailable')
            quality = dict(method=method, shot=row['calibration'].get('shot'),
                           support_frames=support[i], board_support_frames=board_keys,
                           accuracy_metrics=None)
            stream.write(json.dumps(dict(frame_idx=i, timestamp_s=row['timestamp_s'],
                board_observation=board[i], source=quality, floor_flow_available=motion[i] is not None,
                **{name: (values[i]@inverse_scale).tolist() if values[i] is not None else None
                   for name, values in variants.items()}), allow_nan=False)+'\n')
            reprojected.append(dict(frame_idx=i, timestamp_s=row['timestamp_s'],
                calibration=quality, image_to_court_h=h.tolist() if h is not None else None,
                tracks=[project_track(track, h, quality, COURT, (info['width'], info['height']))
                        for track in row['tracks']], possession={
                    name: (row.get('possession') or {}).get(name)
                    for name in ('status', 'controller_track_id', 'controller_person_id',
                                 'controller_identity_segment_id', 'current_player_box_observed')}))
    smooth_minimap_positions(reprojected, info['fps'], cuts)
    with (folder/'frames.jsonl').open('w', encoding='utf8') as stream:
        for row in reprojected:
            stream.write(json.dumps(row, allow_nan=False)+'\n')
    report = dict(status='complete', video=info, source_frames_sha256=digest,
        source_root=str(source.resolve()), automatic_only=True, manual_labels_used=False,
        offline_processing=True, exported_variant=export_variant,
        window_frames=radius, board_geometry='nominal FIBA-style, venue dimensions unverified',
        board_keyframes_accepted=[i for i, evidence in enumerate(board) if evidence['reason'] is None],
        board_decisions=dict(Counter(e['reason'] or 'accepted' for e in board)),
        camera_metrics=metrics, check_points_used_for_fit=False,
        accuracy_metrics=None,
        artifacts_sha256={name: sha256(folder/name) for name in ('camera.jsonl', 'frames.jsonl')})
    write_json(folder/'metadata.json', report)
    write_json(output/'experiment.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checks', type=Path)
    parser.add_argument('--window-s', type=float, default=.33)
    parser.add_argument('--export-variant', choices=('floor_flow', 'floor_backboard_flow'),
                        default='floor_backboard_flow')
    args = parser.parse_args()
    if not .05 <= args.window_s <= .75:
        parser.error('Window must be between .05 and .75 seconds')
    run(args.source, args.video, args.output, args.checks, args.window_s, args.export_variant)


if __name__ == '__main__':
    main()
