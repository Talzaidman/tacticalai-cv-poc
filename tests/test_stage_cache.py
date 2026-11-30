import json

from tacticalai.stage_cache import (record_stage_fingerprint, stage_complete,
                                    stage_fingerprint)


def test_fingerprint_changes_with_stage_inputs_and_model_content(tmp_path):
    model = tmp_path/'weights.pt'
    model.write_bytes(b'initial weights')
    command = ['python', '-m', 'example', '--model', str(model)]
    base = stage_fingerprint('detect', command, {}, 'source', 'video')
    assert stage_fingerprint('detect', command, {}, 'source', 'video') == base
    assert stage_fingerprint('detect', command+['--conf', '0.2'], {}, 'source', 'video') != base
    assert stage_fingerprint('detect', command, {'upstream': 'changed'}, 'source', 'video') != base
    assert stage_fingerprint('detect', command, {}, 'new source', 'video') != base
    assert stage_fingerprint('detect', command, {}, 'source', 'new video') != base
    model.write_bytes(b'updated weights')
    assert stage_fingerprint('detect', command, {}, 'source', 'video') != base


def test_completed_stage_is_reused_only_for_matching_fingerprint(tmp_path):
    stage = tmp_path/'stage'
    stage.mkdir()
    (stage/'experiment.json').write_text(json.dumps({'status': 'complete'}))
    expected = 'sha256:stage-inputs'
    assert not stage_complete(stage, expected)

    record_stage_fingerprint(stage, expected)

    assert stage_complete(stage, expected)
    assert not stage_complete(stage, 'different-inputs')
    (stage/'experiment.json').write_text(json.dumps({'status': 'failed'}))
    assert not stage_complete(stage, expected)
