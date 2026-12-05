"""Export a versioned, decoupled JSON + media bundle for frontend integration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .court import BASKET_OFFSET_M, floor_lines
from .export import sha256, write_json
from .minimap_3d import COURT
from .minimap_3d_cli import load_replay
from .scene_review_cli import (
    MAX_TRACK_GAP_S,
    MAX_TRACK_INTERPOLATION_SPEED_M_S,
    UNCLASSIFIED_EDGE_MARGIN_M,
    hide_unclassified_at_edge,
    interpolate_track_gaps,
)
from .shot_events import infer_shot_events

SCHEMA_VERSION = '1.0.0'


def _lab_to_rgb(lab):
    if lab is None:
        return None
    rgb = cv2.cvtColor(np.asarray([[lab]], dtype=np.float32), cv2.COLOR_Lab2RGB)[0, 0]
    return np.rint(255 * rgb).astype(int).tolist()


def _load_jersey_bundle(jersey_run, clip_name, info, source, staging, scene_frames):
    clip = jersey_run / clip_name
    metadata_path = clip / 'metadata.json'
    manifest_path = jersey_run / 'experiment.json'
    evidence_path = clip / 'jersey_evidence.json'
    enriched_path = clip / 'frames.jsonl'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (
        manifest.get('status') != 'complete'
        or manifest.get('automatic_only') is not True
        or manifest.get('manual_labels_used') is not False
        or metadata.get('status') != 'complete'
        or metadata.get('video') != info
        or metadata['source']['frames_sha256'] != source['frames_sha256']
        or metadata['artifacts_sha256']['frames.jsonl'] != sha256(enriched_path)
        or metadata['artifacts_sha256']['jersey_evidence.json'] != sha256(evidence_path)
    ):
        raise ValueError('Jersey evidence must match the completed automatic scene run')

    with enriched_path.open(encoding='utf-8') as stream:
        for index, (line, frame) in enumerate(zip(stream, scene_frames, strict=True)):
            row = json.loads(line)
            if row['frame_idx'] != index:
                raise ValueError('Jersey export does not follow the source timeline')
            by_track = {item['track_id']: item for item in row['tracks']}
            assigned = {
                (
                    item.get('identity_segment_id') or item.get('source_player_id') or str(item['track_id']),
                    f'T{item["track_id"]}',
                ): item
                for item in row['tracks']
                if item.get('jersey_player_id')
            }
            for box in frame['broadcast']['boxes']:
                match = by_track.get(box['track_id'])
                if match is not None:
                    box['jersey_number'] = match.get('jersey_number')
                    box['jersey_status'] = match.get('jersey_status')
            for track in frame['tracks']:
                match = by_track.get(track['track_id'])
                if match is not None:
                    track['jersey_number'] = match.get('jersey_number')
                    track['jersey_status'] = match.get('jersey_status')
                item = assigned.get((track['key'], track['label']))
                if item is not None:
                    track.update(key=item['jersey_player_id'], label=f'#{item["jersey_number"]}')

    data = json.loads(evidence_path.read_text(encoding='utf-8'))
    segments = []
    for item in data['segments']:
        seg_id = str(item['segment'])
        samples = []
        for sample in sorted(data.get('samples', {}).get(seg_id, []), key=lambda s: s['frame_idx']):
            if not 0 <= sample['frame_idx'] < info['frames']:
                continue
            crop_rel = None
            if sample.get('crop'):
                path = (clip / sample['crop']).resolve()
                if not path.is_relative_to(clip.resolve()) or sha256(path) != sample['crop_sha256']:
                    raise ValueError('Jersey crop does not match its evidence')
                dest = staging / 'jersey-crops' / path.name
                dest.parent.mkdir(exist_ok=True)
                if not dest.exists():
                    shutil.copyfile(path, dest)
                crop_rel = dest.relative_to(staging).as_posix()
            samples.append(
                dict(
                    frame_idx=sample['frame_idx'],
                    timestamp_s=sample.get('timestamp_s'),
                    crop=crop_rel,
                    crop_box_xyxy=sample.get('crop_box_xyxy'),
                    crop_quality=sample.get('crop_quality'),
                    torso_lab=sample.get('torso_lab'),
                    read=sample.get('read'),
                    detections=sample.get('detections', []),
                )
            )
        segments.append(
            dict(
                segment=item['segment'],
                track_id=item['track_id'],
                key=item.get('jersey_player_id')
                or item.get('identity_segment_id')
                or item.get('source_player_id')
                or str(item['track_id']),
                identity_segment_id=item.get('identity_segment_id'),
                source_player_id=item.get('source_player_id'),
                jersey_player_id=item.get('jersey_player_id'),
                jersey_number=item.get('jersey_number'),
                assigned=item.get('jersey_player_id') is not None,
                status=item.get('status'),
                start_frame=item.get('start_frame'),
                end_frame=item.get('end_frame'),
                observed_frames=item.get('observed_frames'),
                source_team_id=item.get('source_team_id'),
                observed_team_id=item.get('observed_team_id'),
                uniform_lab=item.get('uniform_lab'),
                uniform_rgb=_lab_to_rgb(item.get('uniform_lab')),
                support_frames=item.get('support_frames', {}),
                samples=samples,
            )
        )
    return (
        dict(
            schema_version=SCHEMA_VERSION,
            available=True,
            counts=metadata.get('counts', {}),
            segments=segments,
        ),
        dict(
            path=str(jersey_run.resolve()),
            frames_sha256=metadata['artifacts_sha256']['frames.jsonl'],
            evidence_sha256=metadata['artifacts_sha256']['jersey_evidence.json'],
            metadata_sha256=sha256(metadata_path),
        ),
    )


def _load_verified_events(evidence_path, metadata, kind):
    audit_path = evidence_path.with_name(f'{kind}_events.json')
    if not audit_path.is_file():
        return None
    expected = metadata.get('artifacts_sha256', {}).get(audit_path.name)
    if expected is not None and expected != sha256(audit_path):
        raise ValueError(f'{audit_path.name} does not match its run metadata')
    return json.loads(audit_path.read_text(encoding='utf-8'))


def export_bundle(run, video, output, title, jersey_run=None, recompute_shots=False):
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')

    info, _, replay_frames, source = load_replay(run, video, 0.0, None)
    evidence_path = Path(source['frames'])
    metadata = json.loads(evidence_path.with_name('metadata.json').read_text(encoding='utf-8'))
    manifest_src = json.loads((run / 'experiment.json').read_text(encoding='utf-8'))

    with evidence_path.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]

    recomputed_shot_audit = None
    if recompute_shots:
        recomputed_shot_audit = infer_shot_events(rows, info, COURT)

    hidden_observations = 0
    hidden_referee_observations = 0
    blocked_ids = []
    scene_frames = []
    calibration_frames = []
    pose_frames = []
    events_by_id = {}

    for row, replay in zip(rows, replay_frames, strict=True):
        ball = row.get('ball_temporal') or {}
        control = row.get('possession') or {}
        calibration = row.get('calibration') or {}
        cal_evidence = calibration.get('evidence') or {}
        camera_info = cal_evidence.get('camera') or {}

        people = []
        track_by_id = {}
        hidden = set()
        edge_hidden = set()
        referees = set()
        blocked = set()

        for track in row.get('tracks', []):
            tid = track['track_id']
            track_by_id[tid] = track
            label = f'T{tid}'
            if (
                track.get('court_region') == 'outside'
                or track.get('shown_on_minimap') is False
                or track.get('display_on_video') is False
            ):
                blocked.add(label)
            if track.get('role') == 'referee' and track.get('role_source') != 'manual_visual_review':
                hidden_referee_observations += 1
                hidden.add(tid)
                referees.add(label)
            elif hide_unclassified_at_edge(track):
                hidden_observations += 1
                hidden.add(tid)
                edge_hidden.add(label)
            else:
                people.append(track)

        blocked_ids.append(blocked | edge_hidden)

        frame_tracks = []
        for t in replay.tracks:
            if t.label in edge_hidden:
                continue
            tid = int(t.label[1:])
            raw = track_by_id.get(tid, {})
            frame_tracks.append(
                dict(
                    key=t.key,
                    label=t.label,
                    raw_label=t.label,
                    source_key=t.key,
                    track_id=tid,
                    xy=list(t.xy),
                    team=t.team,
                    referee=t.label in referees,
                    handler=t is replay.controller,
                    det_confidence=raw.get('det_confidence'),
                    role=None if raw.get('role_source') == 'manual_visual_review' else raw.get('role'),
                    role_reason=raw.get('role_reason'),
                    role_margin=raw.get('role_margin'),
                    team_reason=raw.get('team_reason'),
                    team_margin_lab=raw.get('team_margin_lab'),
                    position_source=raw.get('position_source'),
                    court_region=raw.get('court_region'),
                    foot_contact_visibility=raw.get('foot_contact_visibility'),
                    minimap_xy_raw_m=raw.get('minimap_xy_raw_m'),
                    jersey_number=raw.get('jersey_number'),
                    jersey_status=raw.get('jersey_status'),
                )
            )

        handler_box = None
        if control.get('controller_track_id') not in hidden:
            handler_box = next(
                (
                    track['bbox_xyxy']
                    for track in people
                    if track.get('player_id') == control.get('controller_person_id')
                    and track['track_id'] == control.get('controller_track_id')
                    and control.get('current_player_box_observed', True)
                ),
                control.get('inferred_controller_bbox_xyxy'),
            )

        ball_overlay = None
        if ball.get('x') is not None and ball.get('y') is not None:
            ball_overlay = dict(
                x=ball['x'],
                y=ball['y'],
                state=ball.get('state'),
                conf=ball.get('conf'),
                segment_id=ball.get('segment_id'),
                position_source=ball.get('position_source'),
            )

        frame_obj = dict(
            frame_idx=row['frame_idx'],
            timestamp_s=row['timestamp_s'],
            shot=calibration.get('shot'),
            camera_rmse_px=camera_info.get('camera_rmse_px'),
            view=[list(pt) for pt in replay.camera_view] if replay.camera_view is not None else None,
            tracks=frame_tracks,
            broadcast=dict(
                boxes=[
                    dict(
                        track_id=track['track_id'],
                        bbox_xyxy=track['bbox_xyxy'],
                        team_id=None if track.get('role_source') == 'manual_visual_review' else track.get('team_id'),
                        role=None if track.get('role_source') == 'manual_visual_review' else track.get('role'),
                        det_confidence=track.get('det_confidence'),
                        jersey_number=track.get('jersey_number'),
                        jersey_status=track.get('jersey_status'),
                    )
                    for track in people
                    if track.get('bbox_xyxy')
                ],
                silhouettes=[
                    dict(
                        track_id=track['track_id'],
                        polygon_xy=track['silhouette_xy'],
                        team_id=None if track.get('role_source') == 'manual_visual_review' else track.get('team_id'),
                        confidence=track.get('silhouette_confidence'),
                    )
                    for track in people
                    if track.get('silhouette_xy')
                ],
                hardware=[
                    dict(
                        kind=item['kind'],
                        track_id=item.get('track_id'),
                        confidence=item.get('confidence'),
                        bbox_xyxy=item['bbox_xyxy'],
                    )
                    for item in row.get('basket_hardware', [])
                ],
                handler=handler_box,
                ball=ball_overlay,
                trail=row.get('ball_display_trail_xy', []),
            ),
            ball_minimap_estimate=row.get('ball_minimap_estimate'),
            possession=dict(
                status=control.get('status'),
                controller_track_id=control.get('controller_track_id'),
                controller_person_id=control.get('controller_person_id'),
                controller_identity_segment_id=control.get('controller_identity_segment_id'),
                controller_role=control.get('controller_role'),
                score=control.get('score'),
                reason=control.get('reason'),
                evidence_source=control.get('evidence_source'),
                support_measurements=control.get('support_measurements'),
            )
            if control
            else None,
            handler_continuity=control.get('status') == 'estimated_control_continuity',
        )

        for kind in ('pass', 'shot'):
            event = row.get(f'{kind}_event')
            if event:
                events_by_id[event['event_id']] = (kind, event)
                frame_obj[kind] = {
                    k: event.get(k)
                    for k in (
                        'event_id',
                        'start_xy_m',
                        'end_xy_m',
                        'phase',
                        'shooter_track_id',
                        'contact_kind',
                        'progress',
                    )
                }
                if kind == 'shot' and row['frame_idx'] == event.get('contact_frame'):
                    frame_obj[kind]['ball_image_xy'] = event.get('ball_image_xy')

        scene_frames.append(frame_obj)

        calibration_frames.append(
            dict(
                frame_idx=row['frame_idx'],
                timestamp_s=row['timestamp_s'],
                shot=calibration.get('shot'),
                method=calibration.get('method'),
                image_to_court_h=row.get('image_to_court_h'),
                correspondences=cal_evidence.get('correspondences'),
                inliers=cal_evidence.get('inliers'),
                raw_fit_rmse_960_px=cal_evidence.get('raw_fit_rmse_960_px'),
                camera=camera_info or None,
            )
        )

        pose_ev = row.get('player_pose_evidence')
        if pose_ev:
            pose_frames.append(pose_ev if isinstance(pose_ev, dict) else dict(frame_idx=row['frame_idx'], entries=pose_ev))

    pass_audit = _load_verified_events(evidence_path, metadata, 'pass')
    shot_audit = recomputed_shot_audit if recompute_shots else _load_verified_events(evidence_path, metadata, 'shot')

    for kind, audit in (('pass', pass_audit), ('shot', shot_audit)):
        if audit:
            for event in audit.get('events', []):
                events_by_id[event['event_id']] = (kind, event)

    timeline = sorted(
        [
            dict(
                kind=kind,
                event_id=event['event_id'],
                frame=event['receive_frame'] if kind == 'pass' else event['contact_frame'],
                release_frame=event.get('release_frame'),
                shooter_track_id=event.get('shooter_track_id'),
                contact_kind=event.get('contact_kind'),
            )
            for kind, event in events_by_id.values()
        ],
        key=lambda item: (item['frame'], item['event_id']),
    )

    backboard_summary = None
    bb_path = evidence_path.with_name('backboard_calibration.json')
    if bb_path.is_file():
        bb_data = json.loads(bb_path.read_text(encoding='utf-8'))
        backboard_summary = {k: v for k, v in bb_data.items() if k != 'frames'}

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='tacticalai-scene-bundle-') as temp:
        staging = Path(temp) / 'bundle'
        staging.mkdir()

        if jersey_run is not None:
            jerseys_payload, jersey_source = _load_jersey_bundle(
                jersey_run, video.stem, info, source, staging, scene_frames
            )
        else:
            jerseys_payload = dict(schema_version=SCHEMA_VERSION, available=False, counts={}, segments=[])
            jersey_source = None

        estimated_positions = interpolate_track_gaps(scene_frames, rows, info['fps'], blocked_ids)

        scene_payload = dict(
            schema_version=SCHEMA_VERSION,
            title=title,
            fps=info['fps'],
            video_size=[info['width'], info['height']],
            court=COURT,
            basket_offset=BASKET_OFFSET_M,
            lines=[line.tolist() for line in floor_lines(COURT)],
            frames=scene_frames,
        )
        events_payload = dict(
            schema_version=SCHEMA_VERSION,
            timeline=timeline,
            passes=pass_audit or dict(configuration=None, events=[]),
            shots=shot_audit or dict(configuration=None, events=[]),
        )
        calibration_payload = dict(
            schema_version=SCHEMA_VERSION,
            backboard_calibration=backboard_summary,
            frames=calibration_frames,
        )
        poses_payload = dict(
            schema_version=SCHEMA_VERSION,
            keypoint_format='coco_17_xy_conf',
            frames=pose_frames,
        )

        video_name = f'broadcast{video.suffix.lower()}'
        shutil.copyfile(video, staging / video_name)
        for name, payload in (
            ('scene.json', scene_payload),
            ('calibration.json', calibration_payload),
            ('poses.json', poses_payload),
        ):
            (staging / name).write_text(
                json.dumps(payload, allow_nan=False, separators=(',', ':')),
                encoding='utf-8',
            )
        write_json(staging / 'events.json', events_payload)
        write_json(staging / 'jerseys.json', jerseys_payload)

        file_names = ['scene.json', 'events.json', 'jerseys.json', 'calibration.json', 'poses.json', video_name]
        files_manifest = {
            name: dict(path=name, size_bytes=(staging / name).stat().st_size, sha256=sha256(staging / name))
            for name in file_names
        }

        manifest_payload = dict(
            schema_version=SCHEMA_VERSION,
            title=title,
            automatic_only=True,
            manual_labels_used=False,
            offline_processing=manifest_src.get('offline_processing', True),
            video=info,
            court=COURT,
            basket_offset=BASKET_OFFSET_M,
            edge_filter=dict(
                margin_m=UNCLASSIFIED_EDGE_MARGIN_M,
                hidden_observations=hidden_observations,
                hidden_referee_observations=hidden_referee_observations,
            ),
            track_interpolation=dict(
                maximum_gap_s=MAX_TRACK_GAP_S,
                maximum_speed_m_s=MAX_TRACK_INTERPOLATION_SPEED_M_S,
                estimated_positions=estimated_positions,
            ),
            recomputed_shot_config=recomputed_shot_audit['configuration'] if recomputed_shot_audit else None,
            counts=metadata.get('counts', {}),
            processing_s=metadata.get('processing_s'),
            limitations=manifest_src.get('limitations', []),
            source=dict(
                frames=source['frames'],
                frames_sha256=source['frames_sha256'],
                metadata_sha256=source['metadata_sha256'],
                experiment_sha256=source['experiment_sha256'],
                jersey=jersey_source,
            ),
            files=files_manifest,
        )
        write_json(staging / 'manifest.json', manifest_payload)
        shutil.move(str(staging), str(output))

    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Completed automatic fusion run directory')
    parser.add_argument('--video', type=Path, required=True, help='Matching source video MP4')
    parser.add_argument('--output', type=Path, required=True, help='New output directory for the scene bundle')
    parser.add_argument('--title', required=True, help='Display title for the exported clip')
    parser.add_argument('--jersey-run', type=Path, help='Optional completed automatic jersey OCR run directory')
    parser.add_argument(
        '--recompute-shots',
        action='store_true',
        help='Apply current shot rules to saved ball and possession evidence',
    )
    args = parser.parse_args()
    export_bundle(
        args.run,
        args.video,
        args.output,
        args.title,
        jersey_run=args.jersey_run,
        recompute_shots=args.recompute_shots,
    )


if __name__ == '__main__':
    main()
