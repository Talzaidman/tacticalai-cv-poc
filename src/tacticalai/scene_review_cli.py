"""Export an interactive, offline 3D review of a completed automatic run."""

import argparse
from importlib.resources import files
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .court import BASKET_OFFSET_M, floor_lines
from .export import sha256
from .minimap_3d import COURT
from .minimap_3d_cli import load_replay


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
            for track in frame['tracks']:
                item = assigned.get((track['key'], track['label']))
                if item is not None:
                    track.update(key=item['jersey_player_id'], label=f'#{item["jersey_number"]}')
    data = json.loads(evidence.read_text(encoding='utf8'))
    reads = []
    for item in data['segments']:
        number = item['jersey_number']
        if number is None:
            continue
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


def export_review(run, video, output, title, jersey_run=None, clip_links=()):
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    info, _, frames, source = load_replay(run, video, 0., None)
    scene = dict(title=title, fps=info['fps'], court=COURT, basket_offset=BASKET_OFFSET_M,
                 clips=clip_links,
                 lines=[line.tolist() for line in floor_lines(COURT)], frames=[
                     dict(view=frame.camera_view,
                          tracks=[dict(key=t.key, label=t.label, xy=t.xy, team=t.team,
                                       handler=t is frame.controller) for t in frame.tracks])
                     for frame in frames])
    template = files('tacticalai').joinpath('scene_review.html').read_text(encoding='utf-8')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.scene-review-', dir=output.parent) as temp:
        staging = Path(temp)/'review'
        staging.mkdir()
        if jersey_run is not None:
            scene['jersey'] = jersey_reads(jersey_run, video.stem, info, source, staging, scene['frames'])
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
    parser.add_argument('--clip-link', action='append', nargs=2, default=[], metavar=('LABEL', 'HREF'))
    args = parser.parse_args()
    export_review(args.run, args.video, args.output, args.title, args.jersey_run, args.clip_link)


if __name__ == '__main__':
    main()
