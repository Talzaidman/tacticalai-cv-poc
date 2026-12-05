import numpy as np

from tacticalai.jersey import (JerseyConfig, apply_decisions, player_segments, read_number, resolve_segments,
                               split_edge_interruptions, split_uniform_changes)
from tacticalai.jersey_cli import followup_schedule


def test_isolated_s_is_a_silhouette_supported_fallback_for_five():
    mask = np.ones((10, 10), dtype=np.uint8)
    letter = dict(text='S', score=.88, polygon=[[2, 2], [7, 2], [7, 7], [2, 7]])
    assert read_number([letter], mask) == dict(number='5', score=.88, ocr_text='S')
    assert read_number([letter], np.zeros_like(mask)) is None
    assert read_number([dict(letter, text='SPORT')], mask) is None
    assert read_number([letter, dict(letter, text='8', score=.73)], mask) == dict(number='8', score=.73)


def test_unclassified_on_court_ocr_never_assigns_jersey_identity():
    frames = [dict(frame_idx=i, tracks=[
        dict(track_id=18, court_region='inside'), dict(track_id=19, court_region='outside')
    ]) for i in range(5)]
    assert not player_segments(frames, 10, JerseyConfig())
    config = JerseyConfig(scan_unclassified=True)
    segments = player_segments(frames, 10, config)
    segment, = segments
    assert segment['track_id'] == 18
    samples = {segment['segment']: [dict(frame_idx=i, read=dict(number='24', score=.98))
                                     for i in (0, 2, 4)]}
    decision, = resolve_segments(frames, segments, samples, 'clip', 10, config)
    assert decision['jersey_number'] == '24'
    assert decision['status'] == 'unclassified_track'
    assert decision['jersey_player_id'] is None


def test_consistent_lower_confidence_reads_require_separated_agreement():
    frames = [dict(frame_idx=i, tracks=[dict(track_id=6, role='player', team_id='B')])
              for i in range(8)]
    config = JerseyConfig()
    segments = player_segments(frames, 10, config)
    samples = {0: [dict(frame_idx=i, read=dict(number='1', score=score))
                   for i, score in [(0, .38), (2, .43), (6, .86)]]}
    decision, = resolve_segments(frames, segments, samples, 'clip', 10, config)
    assert decision['jersey_number'] == '1'
    assert decision['support_frames']['1'] == [0, 2, 6]
    samples[0].append(dict(frame_idx=4, read=dict(number='7', score=.40)))
    decision, = resolve_segments(frames, segments, samples, 'clip', 10, config)
    assert decision['jersey_number'] is None


def test_visual_identity_uses_measured_uniform_and_does_not_join_overlapping_tracks():
    red = [43, 45, 29]
    white = [71, 1, 3]
    frames = []
    for index in range(12):
        tracks = [dict(track_id=7 if index < 6 else 19, role='player', team_id='B'),
                  dict(track_id=31, role='player', team_id='B')]
        frames.append(dict(frame_idx=index, tracks=tracks))
    config = JerseyConfig()
    segments = player_segments(frames, 10, config)

    def samples(color, indices):
        return [dict(frame_idx=index, torso_lab=color, read=dict(number='23', score=.99)) for index in indices]

    evidence = {0: samples(red, (1, 3, 5)), 1: samples(white, (2, 4, 6)),
                2: samples(red, (7, 9, 11))}
    decisions = resolve_segments(frames, segments, evidence, 'clip', 10, config)
    enriched = list(apply_decisions(frames, segments, decisions))
    assert enriched[0]['tracks'][0]['display_label'] == '#23'
    assert enriched[0]['tracks'][0]['jersey_number_source'] == 'backfilled'
    assert enriched[0]['tracks'][0]['player_id'] == enriched[-1]['tracks'][0]['player_id']
    assert enriched[0]['tracks'][0]['player_id'] != enriched[0]['tracks'][1]['player_id']
    assert enriched[0]['tracks'][0]['track_id'] == 7

    evidence[1] = samples(red, (2, 4, 6))
    collisions = resolve_segments(frames, segments, evidence, 'clip', 10, config)
    assert all(item['status'] == 'simultaneous_tracks' and item['jersey_player_id'] is None for item in collisions)


def test_uniform_switch_bounds_backfill_and_one_ocr_outlier_does_not_block_it():
    red, white = [44, 46, 29], [71, 1, 3]
    anchors = [dict(track_id=i, role='player', team_id=team, torso_lab=lab)
               for i, team, lab in [(1, 'A', red), (2, 'A', red), (3, 'B', white), (4, 'B', white)]]
    frames = [dict(frame_idx=i, tracks=[dict(track_id=5, role='player'), *anchors]) for i in range(20)]
    config = JerseyConfig()
    segments = player_segments(frames, 10, config)
    reads = [(0, '23', white), (2, '28', white), (4, '23', white), (6, '23', white), (8, '23', white),
             (12, '13', red), (14, None, red), (16, None, red)]
    evidence = {0: [dict(frame_idx=i, torso_lab=lab, read=dict(number=n, score=.98) if n else None)
                    for i, n, lab in reads]}
    parts, samples = split_uniform_changes(frames, segments, evidence)
    decisions = resolve_segments(frames, parts, samples, 'clip', 10, config)
    output = [f['tracks'][0] for f in apply_decisions(frames, parts, decisions)]
    assert all(row.get('display_label') == '#23' for row in output[:9])
    assert all(row['jersey_number'] is None for row in output[9:])
    assert decisions[1]['status'] == 'insufficient_reads'
    samples[0].append(dict(frame_idx=5, torso_lab=white, read=dict(number='28', score=.98)))
    assert resolve_segments(frames, parts, samples, 'clip', 10, config)[0]['status'] == 'conflicting_reads'


def test_two_strong_reads_need_a_separate_matching_corroboration():
    frames = [dict(frame_idx=i, tracks=[dict(track_id=3, role='player')]) for i in range(12)]
    config = JerseyConfig()
    segments = player_segments(frames, 10, config)

    def read(frame, number, score):
        return dict(frame_idx=frame, read=dict(number=number, score=score))

    strong = [read(0, '13', .95), read(4, '13', .99)]
    for extra in (read(5, '13', .58), read(8, '3', .58), read(8, '13', .54), read(8, '3', .98)):
        decision = resolve_segments(frames, segments, {0: strong + [extra]}, 'clip', 10, config)[0]
        assert decision['jersey_number'] is None
    decision = resolve_segments(frames, segments, {0: strong + [read(8, '13', .58)]}, 'clip', 10, config)[0]
    assert decision['jersey_number'] == '13'
    assert decision['support_frames'] == {'13': [0, 4, 8]}


def test_edge_interruption_blocks_backfill_to_earlier_player():
    config = JerseyConfig()
    for right, expected_parts in [(100, 2), (90, 1)]:
        frames = [dict(frame_idx=i, tracks=[] if i == 2 else [dict(
            track_id=5, role='player', bbox_xyxy=[70, 10, right, 80])]) for i in range(9)]
        segments = player_segments(frames, 10, config)
        samples = {0: [dict(frame_idx=i, read=dict(number='23', score=.99)) for i in (3, 5, 7)]}
        parts, evidence = split_edge_interruptions(frames, segments, samples, 100)
        decisions = resolve_segments(frames, parts, evidence, 'clip', 10, config)
        output = list(apply_decisions(frames, parts, decisions))
        assert len(parts) == expected_parts
        assert output[0]['tracks'][0]['jersey_number'] == (None if right == 100 else '23')
        assert output[3]['tracks'][0]['jersey_number'] == '23'


def test_followup_scans_only_near_supported_read_and_within_segment():
    segments = [dict(segment=0, observations=[(f, 0) for f in range(16, 45)])]
    decisions = [dict(status='insufficient_reads', support_frames={'13': [30]})]
    samples = {0: [dict(frame_idx=30, read=dict(number='13', score=.98)),
                   dict(frame_idx=42, read=dict(number='13', score=.58))]}
    schedule = followup_schedule(segments, decisions, samples, 50, JerseyConfig())
    assert sorted(schedule) == [18, 22, 26, 34, 38]
    decisions[0]['support_frames']['13'].append(38)
    assert not followup_schedule(segments, decisions, samples, 50, JerseyConfig())
    decisions[0]['support_frames']['13'].pop()
    samples[0][1]['read']['number'] = '3'
    assert not followup_schedule(segments, decisions, samples, 50, JerseyConfig())
