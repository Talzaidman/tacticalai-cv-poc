"""Select and link jersey-number evidence from saved player observations."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
import re

import cv2
import numpy as np

from .role_team import decide_team


NUMBER = re.compile(r'[0-9]{1,2}')
TEAM_COLOR_CONFIG = dict(torso_fraction_xyxy=(.25, .20, .75, .50), minimum_torso_pixels=30,
                         minimum_samples=3, minimum_team_margin_lab=8.,
                         maximum_team_distance_lab=40., minimum_team_agreement=.625)


@dataclass(frozen=True)
class JerseyConfig:
    minimum_score: float = .90
    corroboration_score: float = .55
    minimum_reads: int = 3
    sample_spacing_s: float = .16
    track_gap_s: float = .50
    maximum_samples: int = 32
    maximum_uniform_distance_lab: float = 20.
    scan_unclassified: bool = False
    consistent_read_anchor_score: float = .85
    consistent_read_support_score: float = .35


def player_segments(frames, fps, config):
    """Use existing identity boundaries and restart after a gap or camera cut."""
    segments = []
    active = {}
    for frame in frames:
        index = frame['frame_idx']
        if frame.get('ball_camera_cut_reset') or frame.get('calibration', {}).get('cut_status') == 'cut':
            active.clear()
        for row_index, row in enumerate(frame['tracks']):
            raw_id = row.get('track_id')
            role = row.get('role')
            evidence_only = (config.scan_unclassified and role in (None, 'unknown')
                             and row.get('court_region') == 'inside'
                             and row.get('role_source') != 'manual_visual_review')
            if raw_id is None or (role != 'player' and not evidence_only):
                continue
            key = raw_id, row.get('identity_segment_id'), row.get('player_id'), evidence_only
            segment = active.get(key)
            if segment is None or index - segment['observations'][-1][0] > config.track_gap_s * fps:
                segment = dict(segment=len(segments), track_id=raw_id,
                               identity_segment_id=key[1], source_player_id=key[2],
                               evidence_only=evidence_only, observations=[])
                active[key] = segment
                segments.append(segment)
            segment['observations'].append((index, row_index))
    return segments


def torso_crop(image, row):
    """Extract native pixels and the target person's foreground in crop coordinates."""
    x1, y1, x2, y2 = row['bbox_xyxy']
    width, height = x2 - x1, y2 - y1
    left, top, right, bottom = row.get('_jersey_pose_bounds') or (
        x1 + .08 * width, y1 + .20 * height, x2 - .08 * width, y1 + .62 * height)
    x, y = max(0, round(left)), max(0, round(top))
    right, bottom = min(image.shape[1], round(right)), min(image.shape[0], round(bottom))
    polygon = row.get('silhouette_xy')
    if right - x < 18 or bottom - y < 20 or not polygon or len(polygon) < 3:
        return None
    crop = image[y:bottom, x:right].copy()
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    points = np.rint(np.asarray(polygon) - [x, y]).astype(np.int32)
    cv2.fillPoly(mask, [points], 1)
    interior = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8)).astype(bool)
    if np.mean(interior) < .35:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = np.var(cv2.Laplacian(gray, cv2.CV_32F)[interior])
    quality = float(np.sqrt(np.count_nonzero(interior)) * np.log1p(sharpness))
    return crop, mask, [x, y, right, bottom], quality


def read_number(detections, mask):
    """Accept a silhouette-supported number or an isolated OCR lookalike."""
    numbers = []
    lookalikes = []
    for detection in detections:
        text = detection['text']
        if not NUMBER.fullmatch(text) and text != 'S':
            continue
        region = np.zeros_like(mask)
        polygon = np.rint(detection['polygon']).astype(np.int32)
        cv2.fillPoly(region, [polygon], 1)
        area = np.count_nonzero(region)
        if area and np.count_nonzero(region & mask) / area >= .80:
            if text == 'S':
                lookalikes.append(detection)
            else:
                numbers.append(detection)
    if len({d['text'] for d in numbers}) == 1:
        best = max(numbers, key=lambda d: d['score'])
        return dict(number=best['text'], score=best['score'])
    if not numbers and lookalikes:
        best = max(lookalikes, key=lambda d: d['score'])
        return dict(number='5', score=best['score'], ocr_text='S')
    return None


def source_team_centers(frames):
    """Estimate references from the clip's saved team assignments and torso colors."""
    teams = defaultdict(dict)
    for frame in frames:
        for row in frame['tracks']:
            team, color = row.get('team_id'), row.get('torso_lab')
            if row.get('role') == 'player' and team in ('A', 'B') and color is not None:
                key = row.get('player_id') or row.get('track_id')
                teams[team][key] = color
    if any(len(teams[team]) < 2 for team in ('A', 'B')):
        return None
    centers = np.asarray([np.median(list(teams[team].values()), axis=0) for team in ('A', 'B')])
    return centers if np.linalg.norm(centers[0] - centers[1]) >= 20. else None


def split_edge_interruptions(frames, segments, samples, image_width):
    """Stop jersey backfill across a missing observation at a clipped frame edge."""
    margin = .01 * image_width
    result, evidence = [], {}
    for segment in segments:
        observations = segment['observations']
        boundaries = [0]
        for index, ((before, old_row), (after, new_row)) in enumerate(zip(observations, observations[1:]), 1):
            if after == before + 1:
                continue
            old_box = frames[before]['tracks'][old_row]['bbox_xyxy']
            new_box = frames[after]['tracks'][new_row]['bbox_xyxy']
            if max(old_box[0], new_box[0]) <= margin or min(old_box[2], new_box[2]) >= image_width - margin:
                boundaries.append(index)
        boundaries.append(len(observations))
        selected = samples.get(segment['segment'], [])
        for start, stop in zip(boundaries, boundaries[1:]):
            part = observations[start:stop]
            key = len(result)
            result.append(dict(segment, segment=key, observations=part))
            if selected:
                first, last = part[0][0], part[-1][0]
                evidence[key] = [item for item in selected if first <= item['frame_idx'] <= last]
    return result, evidence


def split_uniform_changes(frames, segments, samples):
    """Split sustained color changes and leave the interval between colors unlabeled."""
    centers = source_team_centers(frames)
    if centers is None:
        return segments, samples
    result, evidence = [], {}
    for segment in segments:
        selected = samples.get(segment['segment'], [])
        colors = []
        for item in sorted(selected, key=lambda sample: sample['frame_idx']):
            if item.get('torso_lab') is None:
                continue
            distances = np.linalg.norm(centers - item['torso_lab'], axis=1)
            winner = int(np.argmin(distances))
            if distances[winner] <= TEAM_COLOR_CONFIG['maximum_team_distance_lab'] and (
                    distances[1-winner] - distances[winner] >= TEAM_COLOR_CONFIG['minimum_team_margin_lab']):
                colors.append((winner, item['frame_idx']))
        stable = []
        for color, group in groupby(colors, key=lambda pair: pair[0]):
            indices = [index for _, index in group]
            if len(indices) >= TEAM_COLOR_CONFIG['minimum_samples']:
                if stable and stable[-1][0] == color:
                    stable[-1][2] = indices[-1]
                else:
                    stable.append([color, indices[0], indices[-1]])
        bounds = [(None, None)]
        if len(stable) > 1:
            bounds = [(None, stable[0][2])]
            for index, (_, first, last) in enumerate(stable[1:], 1):
                bounds.append((first, None if index == len(stable)-1 else last))
        for first, last in bounds:
            observations = [(f, r) for f, r in segment['observations']
                            if (first is None or f >= first) and (last is None or f <= last)]
            key = len(result)
            result.append(dict(segment, segment=key, observations=observations))
            if selected:
                evidence[key] = [item for item in selected if (first is None or item['frame_idx'] >= first)
                                 and (last is None or item['frame_idx'] <= last)]
    return result, evidence


def resolve_segments(frames, segments, samples, scope, fps, config):
    """Require repeated reads and refuse links that create simultaneous players."""
    decisions = []
    groups = defaultdict(list)
    centers = source_team_centers(frames)
    for segment in segments:
        observations = segment['observations']
        teams = {frames[f]['tracks'][r].get('team_id') for f, r in observations} - {None}
        source_team = next(iter(teams)) if len(teams) == 1 else None
        observed_team = None
        uniform = None
        evidence = samples.get(segment['segment'], [])
        reads = defaultdict(list)
        corroboration = defaultdict(list)
        consistent = defaultdict(list)
        for item in sorted(evidence, key=lambda item: item['frame_idx']):
            read = item['read']
            if read is None:
                continue
            if read['score'] >= config.consistent_read_support_score:
                consistent[read['number']].append((item['frame_idx'], read['score']))
            if read['score'] < config.minimum_score:
                if read['score'] >= config.corroboration_score:
                    corroboration[read['number']].append(item['frame_idx'])
                continue
            indices = reads[read['number']]
            if not indices or item['frame_idx'] - indices[-1] >= round(config.sample_spacing_s * fps):
                indices.append(item['frame_idx'])
        if not reads and len(consistent) == 1:
            candidate, observations_with_reads = next(iter(consistent.items()))
            anchor = max(observations_with_reads, key=lambda item: item[1])
            if anchor[1] >= config.consistent_read_anchor_score:
                spacing = max(1, round(config.sample_spacing_s * fps))
                indices = [anchor[0]]
                for frame_idx, _ in observations_with_reads:
                    if all(abs(frame_idx - previous) >= spacing for previous in indices):
                        indices.append(frame_idx)
                if len(indices) >= config.minimum_reads:
                    reads[candidate] = sorted(indices)
        number = None
        status = 'unread'
        if reads:
            candidate, indices = max(reads.items(), key=lambda pair: len(pair[1]))
            alternatives = [values for label, values in reads.items() if label != candidate]
            supporting_indices = list(indices)
            if not alternatives and config.minimum_reads > 2 and len(indices) == config.minimum_reads - 1:
                spacing = max(1, round(config.sample_spacing_s * fps))
                extra = next((f for f in corroboration[candidate] if all(abs(f - i) >= spacing for i in indices)), None)
                if extra is not None:
                    supporting_indices = sorted([*indices, extra])
            status = 'insufficient_reads'
            if alternatives and (max(map(len, alternatives)) >= 2 or
                                 len(indices) / sum(map(len, reads.values())) < .75):
                status = 'conflicting_reads'
            elif len(supporting_indices) >= config.minimum_reads:
                number = candidate
                status = 'unclassified_track' if segment.get('evidence_only') else 'confirmed'
                reads[candidate] = supporting_indices
                supporting = [item for item in evidence if item['frame_idx'] in supporting_indices]
                observed_team = decide_team(supporting, 'player', centers, TEAM_COLOR_CONFIG)['team_id']
                colors = [item['torso_lab'] for item in supporting if item.get('torso_lab') is not None]
                if len(colors) >= config.minimum_reads:
                    median = np.median(colors, axis=0)
                    if np.max(np.linalg.norm(np.asarray(colors) - median, axis=1)) <= config.maximum_uniform_distance_lab:
                        uniform = median.tolist()
        frames_seen = {f for f, _ in observations}
        decision = dict(segment=segment['segment'], track_id=segment['track_id'],
                        identity_segment_id=segment['identity_segment_id'], source_player_id=segment['source_player_id'],
                        start_frame=min(frames_seen), end_frame=max(frames_seen), observed_frames=len(frames_seen),
                        jersey_number=number, source_team_id=source_team, uniform_lab=uniform,
                        observed_team_id=observed_team, jersey_player_id=None, status=status, support_frames=dict(reads))
        decisions.append(decision)
        if number is not None and not segment.get('evidence_only'):
            groups[number].append((decision, frames_seen))

    def same_uniform(first, second):
        a, b = first['observed_team_id'], second['observed_team_id']
        if a is not None and b is not None:
            return a == b
        a, b = first['uniform_lab'], second['uniform_lab']
        return (a is not None and b is not None and
                np.linalg.norm(np.subtract(a, b)) <= config.maximum_uniform_distance_lab)

    for number, members in groups.items():
        compatible = {d['segment']: {other['segment'] for other, _ in members
                                      if d is other or same_uniform(d, other)} for d, _ in members}
        for decision, seen in members:
            match = compatible[decision['segment']]
            if any(compatible[other] != match for other in match):
                decision['status'] = 'ambiguous_uniform'
            elif any(decision is not other and other['segment'] in match and seen & frames_seen
                     for other, frames_seen in members):
                decision['status'] = 'simultaneous_tracks'
            else:
                decision['jersey_player_id'] = f'jersey:{scope}:{number}:{min(match)}'
    return decisions


def apply_decisions(frames, segments, decisions):
    """Attach jersey identity to observations while keeping source IDs traceable."""
    labels = {}
    for segment, decision in zip(segments, decisions, strict=True):
        for observation in segment['observations']:
            labels[observation] = decision
    for frame in frames:
        tracks = []
        for row_index, original in enumerate(frame['tracks']):
            row = dict(original)
            decision = labels.get((frame['frame_idx'], row_index))
            row.update(jersey_number=None, jersey_number_source=None, jersey_player_id=None,
                       jersey_status=None, jersey_segment=None)
            if decision is not None:
                number, identity = decision['jersey_number'], decision['jersey_player_id']
                observed = frame['frame_idx'] in decision['support_frames'].get(number, ())
                row.update(jersey_player_id=identity, jersey_status=decision['status'], jersey_segment=decision['segment'])
                if observed or identity is not None:
                    row.update(jersey_number=number, jersey_number_source='observed' if observed else 'backfilled')
                if identity is not None:
                    row.update(source_player_id=original.get('player_id'), player_id=identity,
                               display_label=f'#{number}', display_caption=f'#{number} / T{row["track_id"]}')
            tracks.append(row)
        # Fusion must recompute ball ownership and events if it consumes these identities.
        output = {key: frame[key] for key in ('frame_idx', 'timestamp_s', 'calibration', 'image_to_court_h', 'detections')
                  if key in frame}
        yield dict(output, tracks=tracks)
