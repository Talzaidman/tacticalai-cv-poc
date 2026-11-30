"""Compare diagnostic metrics from two completed pipeline runs."""

import argparse
import json
import math
import statistics
from pathlib import Path


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise ValueError(f'Could not read valid JSON from {path}') from error


def _clip_outputs_from_stage(root, stage):
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f'Run directory does not exist: {root}')
    search_root = root
    if stage is not None:
        relative_stage = Path(stage)
        if relative_stage.is_absolute() or '..' in relative_stage.parts:
            raise ValueError('Stage must be a relative directory within its run')
        search_root = root/relative_stage
        if not search_root.is_dir():
            raise ValueError(f'Stage directory does not exist: {search_root}')

    candidates = {}
    for frames_path in sorted(search_root.rglob('frames.jsonl')):
        folder = frames_path.parent
        metadata_path = folder/'metadata.json'
        if not metadata_path.is_file():
            continue
        metadata = _read_json(metadata_path)
        if not isinstance(metadata, dict):
            raise ValueError(f'Expected an object in {metadata_path}')
        if metadata.get('status') != 'complete':
            continue
        score = (4 if (folder/'pass_events.json').is_file() else 0)
        score += 2 if (folder/'shot_events.json').is_file() else 0
        score += 1 if (folder/'ball_possession.csv').is_file() else 0
        name = folder.name
        candidates.setdefault(name, []).append((score, folder, metadata))
    if not candidates:
        raise ValueError(f'No completed clip results found under {search_root}')

    selected = {}
    for name, matches in candidates.items():
        highest_score = max(score for score, _, _ in matches)
        best = [(folder, metadata) for score, folder, metadata in matches
                if score == highest_score]
        if len(best) > 1:
            raise ValueError(
                f'Multiple equally ranked results found for {name}; select a stage explicitly')
        selected[name] = best[0]
    return selected


def _load_frames(path):
    frames = []
    try:
        with path.open(encoding='utf-8') as stream:
            for line_number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        frame = json.loads(line)
                    except ValueError as error:
                        raise ValueError(f'Invalid JSONL at {path}:{line_number}') from error
                    if not isinstance(frame, dict):
                        raise ValueError(f'Expected a JSON object at {path}:{line_number}')
                    frames.append(frame)
    except OSError as error:
        raise ValueError(f'Could not read {path}') from error
    return frames


def _track_id(track):
    if not isinstance(track, dict):
        raise ValueError('Expected each track row to be a JSON object')
    for key in ('identity_segment_id', 'player_id', 'track_id'):
        value = track.get(key)
        if value is not None:
            return str(value)
    return None


def _frame_time(frame, frame_index, fps, folder):
    frame_id = frame.get('frame_idx')
    if not isinstance(frame_id, int) or isinstance(frame_id, bool) or frame_id != frame_index:
        raise ValueError(f'Expected contiguous zero-based frame indices in {folder}')
    timestamp = frame.get('timestamp_s')
    if timestamp is not None and not _finite_number(timestamp):
        raise ValueError(f'Invalid frame timestamp at {folder}, frame {frame_index}')
    return timestamp if timestamp is not None else frame_index/fps


def summarize_clip(folder, metadata, speed_threshold_m_s):
    frames = _load_frames(folder/'frames.jsonl')
    video = metadata.get('video')
    if not isinstance(video, dict):
        raise ValueError(f'Missing video metadata for {folder}')
    fps = video.get('fps')
    if not _finite_number(fps) or fps <= 0:
        raise ValueError(f'Invalid video frame rate for {folder}')
    declared_frames = video.get('frames')
    if declared_frames is not None:
        if (not isinstance(declared_frames, int) or isinstance(declared_frames, bool) or
                declared_frames != len(frames)):
            raise ValueError(f'Frame count differs from metadata for {folder}')
    track_lengths = {}
    player_positions = {}
    observed_balls = 0
    estimated_possession = 0
    holders = []

    for frame_index, frame in enumerate(frames):
        time_s = _frame_time(frame, frame_index, fps, folder)
        tracks = frame.get('tracks', [])
        if not isinstance(tracks, list):
            raise ValueError(f'Invalid tracks list at {folder}, frame {frame_index}')
        for track in tracks:
            identifier = _track_id(track)
            if identifier is None:
                continue
            track_lengths[identifier] = track_lengths.get(identifier, 0) + 1
            point = track.get('court_xy_m')
            if point is not None:
                if (not isinstance(point, list) or len(point) != 2 or
                        not all(_finite_number(value) for value in point)):
                    raise ValueError(
                        f'Invalid court position for track {identifier}, frame {frame_index}')
                player_positions.setdefault(identifier, []).append(
                    (time_s, float(point[0]), float(point[1])))

        ball = frame.get('ball', {})
        temporal_ball = frame.get('ball_temporal', {})
        if ball.get('status') == 'observed' or temporal_ball.get('state') == 'detected':
            observed_balls += 1
        possession = frame.get('possession', {})
        holder = possession.get('controller_person_id')
        if holder is not None and possession.get('status') != 'unknown':
            estimated_possession += 1
            holders.append(str(holder))

    jumps = 0
    position_transitions = 0
    for positions in player_positions.values():
        positions.sort()
        for previous, current in zip(positions, positions[1:]):
            delta_t = current[0]-previous[0]
            if delta_t <= 0:
                continue
            position_transitions += 1
            speed = ((current[1]-previous[1])**2 +
                     (current[2]-previous[2])**2)**0.5/delta_t
            jumps += speed > speed_threshold_m_s

    switch_count = sum(previous != current for previous, current in zip(holders, holders[1:]))
    pass_count = _event_count(folder/'pass_events.json', 'accepted_events')
    shot_count = _event_count(folder/'shot_events.json', 'events')
    total_frames = len(frames)
    return {
        'frames': total_frames,
        'track_fragments': len(track_lengths),
        'median_track_length_frames': statistics.median(track_lengths.values()) if track_lengths else None,
        f'player_speed_jumps_over_{speed_threshold_m_s:g}_m_s': jumps,
        'player_speed_transitions': position_transitions,
        'ball_observed_frames': observed_balls,
        'ball_observed_coverage': observed_balls/total_frames if total_frames else None,
        'estimated_possession_frames': estimated_possession,
        'holder_switches_between_estimates': switch_count,
        'accepted_pass_events': pass_count,
        'shot_events': shot_count,
        'camera_jitter': None,
        'camera_jitter_note': 'Not computed: no fixed-landmark reference is included in run outputs.',
    }


def _finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and
            math.isfinite(value))


def _event_count(path, key):
    if not path.is_file():
        return None
    document = _read_json(path)
    if not isinstance(document, dict):
        raise ValueError(f'Expected an object in {path}')
    events = document.get(key)
    if isinstance(events, list):
        return len(events)
    if isinstance(events, int) and not isinstance(events, bool):
        return events
    return None


def compare_runs(before, after, speed_threshold_m_s=9.0,
                 before_stage=None, after_stage=None):
    if not _finite_number(speed_threshold_m_s) or speed_threshold_m_s <= 0:
        raise ValueError('Speed threshold must be a finite positive number')
    before_clips = _clip_outputs_from_stage(before, before_stage)
    after_clips = _clip_outputs_from_stage(after, after_stage)
    common = sorted(before_clips.keys() & after_clips.keys())
    if not common:
        raise ValueError('Runs have no clip names in common')

    clips = {}
    for name in common:
        before_folder, before_metadata = before_clips[name]
        after_folder, after_metadata = after_clips[name]
        before_video_info = before_metadata.get('video')
        after_video_info = after_metadata.get('video')
        if not isinstance(before_video_info, dict) or not isinstance(after_video_info, dict):
            raise ValueError(f'Video metadata is missing for clip {name}')
        before_video = before_video_info.get('sha256')
        after_video = after_video_info.get('sha256')
        if not before_video or before_video != after_video:
            raise ValueError(f'Input video hash differs or is missing for clip {name}')
        before_fps = before_video_info.get('fps')
        after_fps = after_video_info.get('fps')
        if (not _finite_number(before_fps) or before_fps <= 0 or
                not _finite_number(after_fps) or after_fps <= 0 or
                not math.isclose(before_fps, after_fps, rel_tol=0, abs_tol=1e-9)):
            raise ValueError(f'Frame rates differ or are invalid for clip {name}')
        before_frames = _load_frames(before_folder/'frames.jsonl')
        after_frames = _load_frames(after_folder/'frames.jsonl')
        if len(before_frames) != len(after_frames):
            raise ValueError(f'Exported frame count differs for clip {name}')
        previous_left_time = previous_right_time = None
        for index, (left_frame, right_frame) in enumerate(zip(before_frames, after_frames)):
            left_time = _frame_time(left_frame, index, before_fps, before_folder)
            right_time = _frame_time(right_frame, index, after_fps, after_folder)
            if ((previous_left_time is not None and left_time <= previous_left_time) or
                    (previous_right_time is not None and right_time <= previous_right_time)):
                raise ValueError(f'Timestamps are not strictly increasing for clip {name}')
            if not math.isclose(left_time, right_time, rel_tol=0, abs_tol=1e-6):
                raise ValueError(f'Timestamps do not align for clip {name}, frame {index}')
            previous_left_time, previous_right_time = left_time, right_time
        left = summarize_clip(before_folder, before_metadata, speed_threshold_m_s)
        right = summarize_clip(after_folder, after_metadata, speed_threshold_m_s)
        delta = {}
        for key, value in left.items():
            other = right.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and isinstance(other, (int, float)):
                delta[key] = other-value
            else:
                delta[key] = None
        clips[name] = dict(video_sha256=before_video,
                           before_folder=str(before_folder.resolve()),
                           after_folder=str(after_folder.resolve()),
                           before=left, after=right, delta=delta)
    return dict(before=str(before.resolve()), after=str(after.resolve()),
                speed_threshold_m_s=speed_threshold_m_s,
                interpretation='Descriptive output differences only; these are not accuracy metrics.',
                clips=clips)


def _markdown(report):
    lines = [
        '# Pipeline run comparison', '',
        report['interpretation'], '',
        '| Clip | Metric | Before | After | Change |',
        '|---|---|---:|---:|---:|',
    ]
    for clip, item in report['clips'].items():
        for metric, before in item['before'].items():
            after = item['after'].get(metric)
            delta = item['delta'].get(metric)
            if metric.endswith('_note'):
                continue
            lines.append(f'| {clip} | {metric} | {before} | {after} | {delta} |')
        note = item['after'].get('camera_jitter_note')
        if note:
            lines.append(f'| {clip} | camera_jitter_note | {note} | {note} | — |')
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True,
                        help='JSON output path; a Markdown report uses the same stem.')
    parser.add_argument('--speed-threshold-m-s', type=float, default=9.0)
    parser.add_argument('--before-stage', type=Path,
                        help='Result stage directory relative to --before.')
    parser.add_argument('--after-stage', type=Path,
                        help='Result stage directory relative to --after.')
    args = parser.parse_args()
    report = compare_runs(args.before, args.after, args.speed_threshold_m_s,
                          args.before_stage, args.after_stage)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    args.output.with_suffix('.md').write_text(_markdown(report), encoding='utf-8')
    print(f'Wrote {args.output} and {args.output.with_suffix(".md")}')


if __name__ == '__main__':
    main()
