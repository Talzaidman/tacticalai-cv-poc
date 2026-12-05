"""Export an interactive, offline 3D review of a completed automatic run."""

import argparse
import math
from importlib.resources import files
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .court import BASKET_OFFSET_M, floor_lines
from .export import sha256
from .minimap_3d import COURT, valid_point
from .minimap_3d_cli import load_replay
from .shot_events import infer_shot_events


UNCLASSIFIED_EDGE_MARGIN_M = .75
MAX_TRACK_GAP_S = .5
MAX_TRACK_INTERPOLATION_SPEED_M_S = 12.


def interpolate_track_gaps(frames, rows, fps, blocked_ids):
    previous = {}
    count = 0
    scene = None
    max_missing = math.floor(MAX_TRACK_GAP_S * fps)
    for index, (frame, row, blocked) in enumerate(zip(frames, rows, blocked_ids, strict=True)):
        shot = (row.get('calibration') or {}).get('shot')
        if shot is None or shot != scene or row.get('ball_camera_cut_reset'):
            previous.clear()
        scene = shot
        for key in list(previous):
            if key[0] in blocked:
                del previous[key]
        for track in frame['tracks']:
            key = (track['raw_label'], track['source_key'], track['key'], track['team'], track['referee'])
            left, anchor = previous.get(key, (index, track))
            previous[key] = index, track
            span = index - left
            if (not 1 < span <= max_missing + 1
                    or math.dist(anchor['xy'], track['xy']) > MAX_TRACK_INTERPOLATION_SPEED_M_S * span / fps):
                continue
            if any(item['raw_label'] == track['raw_label']
                   for middle in range(left + 1, index) for item in frames[middle]['tracks']):
                continue
            for middle in range(left + 1, index):
                fraction = (middle - left) / span
                xy = [a + (b - a) * fraction for a, b in zip(anchor['xy'], track['xy'], strict=True)]
                frames[middle]['tracks'].append(dict(track, xy=xy, handler=False, interpolated=True))
                count += 1
    return count


def hide_unclassified_at_edge(track):
    if track.get('team_id') in ('A', 'B') and track.get('role_source') != 'manual_visual_review':
        return False
    point = valid_point(track.get('court_xy_m'))
    if point is None:
        return False
    x, y = point
    dx = min(x, COURT['length_m'] - x)
    dy = min(y, COURT['width_m'] - y)
    distance = min(dx, dy) if dx >= 0 and dy >= 0 else np.hypot(min(0, dx), min(0, dy))
    return distance <= UNCLASSIFIED_EDGE_MARGIN_M


def jersey_reads(run, clip_name, info, source, staging, scene_frames):
    clip = run / clip_name
    metadata = json.loads((clip/'metadata.json').read_text(encoding='utf8'))
    manifest = json.loads((run/'experiment.json').read_text(encoding='utf8'))
    evidence = clip/'jersey_evidence.json'
    enriched = clip/'frames.jsonl'
    if (manifest.get('status') != 'complete' or manifest.get('automatic_only') is not True
            or manifest.get('manual_labels_used') is not False or metadata.get('status') != 'complete'
            or metadata.get('video') != info or metadata['source']['frames_sha256'] != source['frames_sha256']
            or metadata['artifacts_sha256']['frames.jsonl'] != sha256(enriched)
            or metadata['artifacts_sha256']['jersey_evidence.json'] != sha256(evidence)):
        raise ValueError('Jersey evidence must match the completed automatic scene run')
    with enriched.open(encoding='utf8') as stream:
        for index, (line, frame) in enumerate(zip(stream, scene_frames, strict=True)):
            row = json.loads(line)
            if row['frame_idx'] != index:
                raise ValueError('Jersey export does not follow the source timeline')
            assigned = {(item.get('identity_segment_id') or item.get('source_player_id') or str(item['track_id']),
                         f'T{item["track_id"]}'): item for item in row['tracks'] if item.get('jersey_player_id')}
            jersey_by_track = {item['track_id']: item['jersey_number'] for item in assigned.values()}
            for box in frame['broadcast']['boxes']:
                box.append(jersey_by_track.get(box[0]))
            for track in frame['tracks']:
                item = assigned.get((track['key'], track['label']))
                if item is not None:
                    track.update(key=item['jersey_player_id'], label=f'#{item["jersey_number"]}')
    data = json.loads(evidence.read_text(encoding='utf8'))
    reads = []
    for item in data['segments']:
        number = item['jersey_number']
        if number is None:
            if item['status'] != 'insufficient_reads' or len(item['support_frames']) != 1:
                continue
            number = next(iter(item['support_frames']))
        supporting = set(item['support_frames'][number])
        samples = []
        for sample in sorted(data['samples'][str(item['segment'])], key=lambda row: row['frame_idx']):
            if sample['frame_idx'] not in supporting or not 0 <= sample['frame_idx'] < info['frames']:
                continue
            path = (clip/sample['crop']).resolve()
            if not path.is_relative_to(clip.resolve()) or sha256(path) != sample['crop_sha256']:
                raise ValueError('Jersey crop does not match its evidence')
            dest = staging/'jersey-crops'/path.name
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, dest)
            samples.append(dict(frame=sample['frame_idx'], crop=dest.relative_to(staging).as_posix()))
        uniform = item.get('uniform_lab')
        rgb = None if uniform is None else np.rint(255 * cv2.cvtColor(
            np.asarray([[uniform]], dtype=np.float32), cv2.COLOR_Lab2RGB)[0, 0]).astype(int).tolist()
        reads.append(dict(number=number, track=item['track_id'], key=item['jersey_player_id'] or item['identity_segment_id'] or
                          item['source_player_id'] or str(item['track_id']), status=item['status'],
                          assigned=item['jersey_player_id'] is not None, samples=samples, uniform=rgb))
    return dict(reads=reads, sampled=metadata['counts']['sampled_crops'],
                assigned=metadata['counts']['jersey_player_ids'])


def export_review(run, video, output, title, jersey_run=None, clip_links=(), recompute_shots=False):
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    info, _, frames, source = load_replay(run, video, 0., None)
    scene = dict(title=title, fps=info['fps'], court=COURT, basket_offset=BASKET_OFFSET_M,
                 clips=clip_links,
                 lines=[line.tolist() for line in floor_lines(COURT)], frames=[
                     dict(view=frame.camera_view,
                          tracks=[dict(key=t.key, label=t.label, raw_label=t.label, source_key=t.key,
                                       xy=t.xy, team=t.team, referee=False,
                                       handler=t is frame.controller) for t in frame.tracks])
                     for frame in frames])
    scene['video_size'] = [info['width'], info['height']]
    events = {}
    evidence_path = Path(source['frames'])
    with evidence_path.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    if recompute_shots:
        shot_audit = infer_shot_events(rows, info, COURT)
        scene['recomputed_shot_config'] = shot_audit['configuration']
    hidden_observations = 0
    hidden_referee_observations = 0
    blocked_ids = []
    for row, frame in zip(rows, scene['frames'], strict=True):
        ball = row.get('ball_temporal') or {}
        control = row.get('possession') or {}
        people = []
        hidden = set()
        edge_hidden = set()
        referees = set()
        blocked = set()
        for track in row.get('tracks', []):
            label = f'T{track["track_id"]}'
            if (track.get('court_region') == 'outside' or track.get('shown_on_minimap') is False
                    or track.get('display_on_video') is False):
                blocked.add(label)
            if track.get('role') == 'referee' and track.get('role_source') != 'manual_visual_review':
                hidden_referee_observations += 1
                hidden.add(track['track_id'])
                referees.add(label)
            elif hide_unclassified_at_edge(track):
                hidden_observations += 1
                hidden.add(track['track_id'])
                edge_hidden.add(label)
            else:
                people.append(track)
        frame['tracks'] = [track for track in frame['tracks'] if track['label'] not in edge_hidden]
        for track in frame['tracks']:
            track['referee'] = track['label'] in referees
        blocked_ids.append(blocked | edge_hidden)
        handler_box = None
        if control.get('controller_track_id') not in hidden:
            handler_box = next((track['bbox_xyxy'] for track in people
                                if track.get('player_id') == control.get('controller_person_id')
                                and track['track_id'] == control.get('controller_track_id')
                                and control.get('current_player_box_observed', True)),
                               control.get('inferred_controller_bbox_xyxy'))
        frame['broadcast'] = dict(
            boxes=[[track['track_id'], track['bbox_xyxy'], track.get('team_id')]
                   for track in people if track.get('bbox_xyxy')],
            silhouettes=[[track['silhouette_xy'], track.get('team_id')]
                         for track in people if track.get('silhouette_xy')],
            hardware=[[item['kind'], item['bbox_xyxy']] for item in row.get('basket_hardware', [])],
            handler=handler_box,
            ball=[ball['x'], ball['y'], ball['state']] if ball.get('x') is not None and ball.get('y') is not None else None,
            trail=row.get('ball_display_trail_xy', []),
        )
        for kind in ('pass', 'shot'):
            event = row.get(f'{kind}_event')
            if event:
                events[event['event_id']] = (kind, event)
                frame[kind] = {key: event.get(key) for key in (
                    'start_xy_m', 'end_xy_m', 'phase', 'shooter_track_id', 'contact_kind', 'progress')}
                if kind == 'shot' and row['frame_idx'] == event['contact_frame']:
                    frame[kind]['ball_image_xy'] = event.get('ball_image_xy')
        frame['handler_continuity'] = control.get('status') == 'estimated_control_continuity'
    scene['edge_filter'] = dict(margin_m=UNCLASSIFIED_EDGE_MARGIN_M, hidden_observations=hidden_observations,
                                hidden_referee_observations=hidden_referee_observations)
    metadata = json.loads(evidence_path.with_name('metadata.json').read_text(encoding='utf-8'))
    for kind in ('pass', 'shot'):
        if kind == 'shot' and recompute_shots:
            continue
        audit = evidence_path.with_name(f'{kind}_events.json')
        if audit.is_file():
            if metadata.get('artifacts_sha256', {}).get(audit.name) != sha256(audit):
                raise ValueError(f'{audit.name} does not match its run metadata')
            for event in json.loads(audit.read_text(encoding='utf-8'))['events']:
                events[event['event_id']] = (kind, event)
    scene['events'] = sorted([
        dict(kind=kind, frame=event['receive_frame'] if kind == 'pass' else event['contact_frame'],
             release_frame=event.get('release_frame'), shooter_track_id=event.get('shooter_track_id'))
        for kind, event in events.values()
    ], key=lambda event: event['frame'])
    template = files('tacticalai').joinpath('scene_review.html').read_text(encoding='utf-8')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.scene-review-', dir=output.parent) as temp:
        staging = Path(temp)/'review'
        staging.mkdir()
        if jersey_run is not None:
            scene['jersey'] = jersey_reads(jersey_run, video.stem, info, source, staging, scene['frames'])
        scene['track_interpolation'] = dict(
            maximum_gap_s=MAX_TRACK_GAP_S, maximum_speed_m_s=MAX_TRACK_INTERPOLATION_SPEED_M_S,
            estimated_positions=interpolate_track_gaps(scene['frames'], rows, info['fps'], blocked_ids))
        payload = json.dumps(scene, allow_nan=False, separators=(',', ':')).replace('<', '\\u003c')
        shutil.copyfile(video, staging/f'broadcast{video.suffix.lower()}')
        page = template.replace('__VIDEO_EXTENSION__', video.suffix.lower())
        (staging/'index.html').write_text(page.replace('__SCENE_DATA__', payload), encoding='utf-8')
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--title', required=True)
    parser.add_argument('--jersey-run', type=Path)
    parser.add_argument('--recompute-shots', action='store_true',
                        help='Apply current shot rules to saved ball and possession evidence')
    parser.add_argument('--clip-link', action='append', nargs=2, default=[], metavar=('LABEL', 'HREF'))
    args = parser.parse_args()
    export_review(args.run, args.video, args.output, args.title, args.jersey_run, args.clip_link,
                  recompute_shots=args.recompute_shots)


if __name__ == '__main__':
    main()
