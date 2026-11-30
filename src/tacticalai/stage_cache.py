"""Fingerprint helpers for safely resuming completed pipeline stages."""

import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def stage_fingerprint(stage: str, command: list[str], upstream: dict[str, str],
                      source_sha256: str, video_sha256: str) -> str:
    model_hashes = {}
    for argument in command:
        model = Path(argument)
        if model.suffix == '.pt' and model.is_file():
            model_hashes[str(model)] = file_sha256(model)
    content = dict(stage=stage, command=[str(value) for value in command],
                   source_sha256=source_sha256, video_sha256=video_sha256,
                   upstream=upstream, model_sha256s=model_hashes)
    encoded = json.dumps(content, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def stage_complete(path: Path, expected_fingerprint: str) -> bool:
    try:
        manifest = json.loads((path/'experiment.json').read_text(encoding='utf-8'))
        fingerprint = json.loads((path/'stage-fingerprint.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return (isinstance(manifest, dict) and manifest.get('status') == 'complete' and
            isinstance(fingerprint, dict) and
            fingerprint.get('fingerprint') == expected_fingerprint)


def record_stage_fingerprint(path: Path, expected_fingerprint: str) -> None:
    try:
        manifest = json.loads((path/'experiment.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise RuntimeError(f'Cannot fingerprint stage without a readable manifest: {path}') from error
    if not isinstance(manifest, dict) or manifest.get('status') != 'complete':
        raise RuntimeError(f'Cannot fingerprint incomplete stage: {path}')
    target = path/'stage-fingerprint.json'
    temporary = path/'stage-fingerprint.json.tmp'
    temporary.write_text(json.dumps(dict(fingerprint=expected_fingerprint), indent=2),
                         encoding='utf-8')
    temporary.replace(target)
