"""Offline minimap links between successive estimated ball handlers."""
from dataclasses import asdict, dataclass
from itertools import pairwise
import math


@dataclass(frozen=True)
class PassConfig:
    endpoint_hold_s: float = .35
    maximum_endpoint_interpolation_s: float = .50

    def __post_init__(self):
        if any(not math.isfinite(value) or value < 0 for value in asdict(self).values()):
            raise ValueError('Minimap pass durations must be finite and non-negative')


def _owner(frame):
    return frame['possession'].get('controller_person_id')


def _runs(frames):
    result=[]
    first=0
    while first < len(frames):
        owner=_owner(frames[first])
        last=first
        while last+1 < len(frames) and _owner(frames[last+1]) == owner:
            last += 1
        result.append((first,last,owner))
        first=last+1
    return result


def _point(value):
    if value is not None and len(value) == 2 and all(math.isfinite(float(x)) for x in value):
        return [float(x) for x in value]
    return None


def _endpoint(frames, run, reverse=False):
    first,last,_=run
    indexes=range(last,first-1,-1) if reverse else range(first,last+1)
    for index in indexes:
        point = _point(frames[index]['possession'].get('minimap_xy_m'))
        if point is not None:
            return index, point, dict(
                source='observed_controller_minimap',anchor_frames=[index],
                offline_future_frames_used=False)
    return None,None,None


def _row_position(frame,owner,identity_segment=None):
    for row in frame['tracks']:
        if (row.get('player_id') != owner or row.get('role') != 'player' or
                not row.get('display_on_video',True)):
            continue
        if identity_segment is not None and row.get('identity_segment_id') != identity_segment:
            continue
        point=row.get('minimap_xy_m')
        if (point is not None and len(point)==2 and
                all(math.isfinite(float(value)) for value in point)):
            return [float(point[0]),float(point[1])],row.get('identity_segment_id')
    return None,None


def _interpolated_endpoint(frames,anchor,owner,fps,maximum_s):
    """Interpolate only between nearby valid positions of the same identity."""
    shot=frames[anchor].get('calibration',{}).get('shot')
    identity=frames[anchor]['possession'].get('controller_identity_segment_id')
    if identity is None:
        row=next((row for row in frames[anchor]['tracks']
                  if row.get('player_id')==owner),None)
        identity=None if row is None else row.get('identity_segment_id')
    limit=max(1,math.floor(maximum_s*fps+1e-9))
    anchors=[]
    for direction in (-1,1):
        found=None
        for offset in range(1,limit+1):
            index=anchor+direction*offset
            if not 0<=index<len(frames):
                break
            if frames[index].get('calibration',{}).get('shot') != shot:
                break
            point,row_identity=_row_position(frames[index],owner,identity)
            if point is not None and (identity is None or row_identity==identity):
                found=(index,point);break
        anchors.append(found)
    left,right=anchors
    if left is None or right is None or right[0]-left[0] > limit:
        return None,None
    weight=(anchor-left[0])/(right[0]-left[0])
    point=[(1-weight)*a+weight*b for a,b in zip(left[1],right[1])]
    quality=dict(source='bounded_same_identity_interpolation',
                 anchor_frames=[left[0],right[0]],identity_segment_id=identity,
                 interpolation_span_s=(right[0]-left[0])/fps,
                 offline_future_frames_used=True)
    return point,quality


def _resolve_endpoint(frames, run, fps, config, *, reverse=False):
    index, point, quality = _endpoint(frames, run, reverse)
    if point is not None:
        return index, point, quality
    anchor = run[1] if reverse else run[0]
    point, quality = _interpolated_endpoint(
        frames, anchor, run[2], fps, config.maximum_endpoint_interpolation_s)
    return anchor if point is not None else None, point, quality


def _same_scene(frames, first, last):
    shot = frames[first].get('calibration', {}).get('shot')
    return all(
        frame.get('calibration', {}).get('shot') == shot and not frame.get('ball_camera_cut_reset')
        for frame in frames[first + 1:last + 1]
    )


def _interpolate_marker(frames, first, last, start, end, source):
    for index in range(first + 1, last + 1):
        if frames[index]['ball_minimap_estimate'] is None:
            progress = (index - first) / (last - first)
            point = [a + (b - a) * progress for a, b in zip(start, end)]
            frames[index]['ball_minimap_estimate'] = dict(xy_m=point, source=source)


def infer_pass_events(frames, fps, config=PassConfig()):
    """Link every change of estimated handler and infer a display-only ball marker."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid FPS')
    for frame in frames:
        owner = _owner(frame)
        point = _point(frame['possession'].get('minimap_xy_m')) if owner is not None else None
        frame['pass_event'] = None
        frame['ball_minimap_estimate'] = (
            dict(xy_m=point, source='estimated_handler_floor_position') if point is not None else None)

    hold = math.floor(config.endpoint_hold_s * fps + 1e-9)
    handlers = [run for run in _runs(frames) if run[2] is not None]
    for first, last, _ in handlers:
        anchors = (index for index in range(first, last + 1) if frames[index]['ball_minimap_estimate'])
        for left, right in pairwise(anchors):
            if right - left > 1 and _same_scene(frames, left, right):
                start = frames[left]['ball_minimap_estimate']['xy_m']
                end = frames[right]['ball_minimap_estimate']['xy_m']
                _interpolate_marker(frames, left, right, start, end, 'interpolated_same_handler_gap')

    events = []
    for source, target in pairwise(handlers):
        source_last, receive = source[1], target[0]
        changed_handler = source[2] != target[2]
        source_index, start, source_quality = _resolve_endpoint(
            frames, source, fps, config, reverse=True)
        target_index, end, target_quality = _resolve_endpoint(frames, target, fps, config)
        drawable = start is not None and end is not None
        same_scene = _same_scene(frames, source_last, receive)
        if drawable and same_scene:
            marker_source = 'interpolated_handler_change' if changed_handler else 'interpolated_same_handler_gap'
            _interpolate_marker(frames, source_last, receive, start, end, marker_source)
        if not changed_handler:
            continue

        release = source_last + 1
        display_start = release if same_scene else receive
        display_end = min(len(frames) - 1, receive + hold)
        event = dict(
            event_id=f'pass-{len(events) + 1:04d}',
            source_player_id=source[2], target_player_id=target[2],
            release_frame=release, receive_frame=receive,
            display_start_frame=display_start if drawable else None,
            display_end_frame=display_end if drawable else None,
            start_xy_m=start, end_xy_m=end,
            source_position_frame=source_index, target_position_frame=target_index,
            source_position_quality=source_quality, target_position_quality=target_quality,
            drawable=drawable, same_scene=same_scene,
            method='offline_handler_change_endpoint_interpolation',
            true_airborne_trajectory_known=False,
        )
        events.append(event)

    for index, event in enumerate(events):
        if not event['drawable']:
            continue
        if index + 1 < len(events):
            event['display_end_frame'] = min(
                event['display_end_frame'], events[index + 1]['release_frame'] - 1)
        source_last = event['release_frame'] - 1
        receive = event['receive_frame']
        for frame_index in range(event['display_start_frame'], event['display_end_frame'] + 1):
            progress = (min(frame_index, receive) - source_last) / (receive - source_last)
            frames[frame_index]['pass_event'] = dict(
                event, progress=progress,
                phase='interpolated_between_handlers' if frame_index < receive else 'endpoint_hold')
    return dict(configuration=asdict(config), events=events, accepted_events=len(events),
                drawable_events=sum(event['drawable'] for event in events),
                airborne_ball_depth_estimated=False, offline_future_frames_used=True)
