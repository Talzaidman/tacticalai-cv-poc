import json

import pytest

from scripts.compare_runs import _clip_outputs_from_stage, compare_runs


def write_run(root, clip, video_hash, frames):
    output = root/clip
    output.mkdir(parents=True, exist_ok=True)
    (output/'metadata.json').write_text(json.dumps({
        'status': 'complete',
        'video': {'sha256': video_hash, 'fps': 25},
    }))
    (output/'frames.jsonl').write_text(
        ''.join(json.dumps(frame)+'\n' for frame in frames))
    return output


def test_comparison_reports_diagnostic_metrics_and_requires_same_video(tmp_path):
    before = tmp_path/'before'
    after = tmp_path/'after'
    before.mkdir()
    after.mkdir()
    first = [
        {'frame_idx': 0, 'timestamp_s': 0, 'tracks': [{'track_id': 1, 'court_xy_m': [0, 0]}],
         'ball': {'status': 'unknown'}, 'possession': {'status': 'unknown'}},
        {'frame_idx': 1, 'timestamp_s': 1, 'tracks': [{'track_id': 1, 'court_xy_m': [1, 0]}],
         'ball_temporal': {'state': 'detected'},
         'possession': {'status': 'estimated_control', 'controller_person_id': 'p1'}},
    ]
    second = [
        {'frame_idx': 0, 'timestamp_s': 0, 'tracks': [{'track_id': 1, 'court_xy_m': [0, 0]}],
         'ball': {'status': 'observed'},
         'possession': {'status': 'estimated_control', 'controller_person_id': 'p2'}},
        {'frame_idx': 1, 'timestamp_s': 1, 'tracks': [{'track_id': 1, 'court_xy_m': [10, 0]}],
         'ball': {'status': 'observed'},
         'possession': {'status': 'estimated_control', 'controller_person_id': 'p1'}},
    ]
    write_run(before, 'clip', 'same-video', first)
    write_run(after, 'clip', 'same-video', second)
    (before/'clip'/'pass_events.json').write_text(json.dumps({'accepted_events': 2}))
    (after/'clip'/'pass_events.json').write_text(json.dumps({'accepted_events': 3}))
    (after/'clip'/'shot_events.json').write_text(json.dumps({'events': [{'event_id': 's1'}]}))

    report = compare_runs(before, after)

    metrics = report['clips']['clip']
    assert metrics['before']['ball_observed_coverage'] == 0.5
    assert metrics['after']['ball_observed_coverage'] == 1
    assert metrics['before']['track_fragments'] == metrics['after']['track_fragments'] == 1
    assert metrics['after']['player_speed_jumps_over_9_m_s'] == 1
    assert metrics['after']['holder_switches_between_estimates'] == 1
    assert metrics['before']['accepted_pass_events'] == 2
    assert metrics['after']['shot_events'] == 1
    assert metrics['delta']['ball_observed_coverage'] == 0.5
    assert metrics['after']['camera_jitter'] is None

    metadata = json.loads((after/'clip'/'metadata.json').read_text())
    metadata['video']['sha256'] = 'different-video'
    (after/'clip'/'metadata.json').write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='video hash'):
        compare_runs(before, after)


@pytest.mark.parametrize('bad_threshold', [float('nan'), float('inf'), 0])
def test_comparison_rejects_nonfinite_or_nonpositive_speed_threshold(tmp_path, bad_threshold):
    with pytest.raises(ValueError, match='finite positive'):
        compare_runs(tmp_path, tmp_path, bad_threshold)


def test_comparison_rejects_different_frame_counts_and_timestamps(tmp_path):
    before = tmp_path/'before'
    after = tmp_path/'after'
    before.mkdir()
    after.mkdir()
    frames = [{'frame_idx': i, 'timestamp_s': i/25, 'tracks': []} for i in range(2)]
    write_run(before, 'clip', 'same-video', frames)
    write_run(after, 'clip', 'same-video', frames[:1])
    with pytest.raises(ValueError, match='frame count'):
        compare_runs(before, after)

    write_run(after, 'clip', 'same-video', [
        frames[0], dict(frames[1], timestamp_s=.5)])
    with pytest.raises(ValueError, match='Timestamps do not align'):
        compare_runs(before, after)


def test_explicit_stage_selection_resolves_ambiguous_run_outputs(tmp_path):
    before = tmp_path/'before'
    after = tmp_path/'after'
    before.mkdir()
    after.mkdir()
    frame = [{'frame_idx': 0, 'timestamp_s': 0, 'tracks': []}]
    write_run(before/'candidate-a', 'clip', 'same-video', frame)
    write_run(before/'candidate-b', 'clip', 'same-video', frame)
    write_run(after/'candidate-b', 'clip', 'same-video', frame)

    with pytest.raises(ValueError, match='select a stage explicitly'):
        _clip_outputs_from_stage(before, None)
    assert compare_runs(before, after, before_stage='candidate-b',
                        after_stage='candidate-b')['clips']['clip']['before']['frames'] == 1


def test_comparison_rejects_nonfinite_court_coordinates(tmp_path):
    before = tmp_path/'before'
    after = tmp_path/'after'
    before.mkdir()
    after.mkdir()
    frames = [{'frame_idx': 0, 'timestamp_s': 0,
               'tracks': [{'track_id': 1, 'court_xy_m': [float('nan'), 0]}]}]
    write_run(before, 'clip', 'same-video', frames)
    write_run(after, 'clip', 'same-video', frames)
    with pytest.raises(ValueError, match='Invalid court position'):
        compare_runs(before, after)
