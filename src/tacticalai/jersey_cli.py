"""Read jersey numbers from a completed automatic run and its original video."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np

from .calibration_cli import video_info
from .export import sha256, write_json
from .jersey import (TEAM_COLOR_CONFIG, JerseyConfig, apply_decisions, player_segments, read_number,
                     resolve_segments, split_edge_interruptions, split_uniform_changes, torso_crop)
from .role_team import torso_color


def load_source(source, video, info):
    manifest_path = source / 'experiment.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if (manifest.get('status') != 'complete' or manifest.get('automatic_only') is not True
            or manifest.get('manual_labels_used') is not False):
        raise ValueError('Source must be a completed automatic run without manual labels')
    clip = source / video.stem
    metadata_path = clip / 'metadata.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf8'))
    if metadata.get('status') != 'complete' or metadata.get('video') != info:
        raise ValueError('Original video does not match source metadata')
    frames_path = clip / 'frames.jsonl'
    frame_hash = sha256(frames_path)
    if metadata.get('artifacts_sha256', {}).get('frames.jsonl') != frame_hash:
        raise ValueError('Saved frames do not match source metadata')
    with frames_path.open(encoding='utf8') as stream:
        frames = [json.loads(line) for line in stream]
    if len(frames) != info['frames'] or not math.isfinite(info['fps']) or info['fps'] <= 0:
        raise ValueError('Saved frames and original video must have the same valid timeline')
    for index, frame in enumerate(frames):
        if frame['frame_idx'] != index or not math.isclose(frame['timestamp_s'], index / info['fps'], abs_tol=1e-6):
            raise ValueError(f'Saved frame timeline disagrees with video at frame {index}')
    return frames, dict(frames=str(frames_path.resolve()), frames_sha256=frame_hash,
                        metadata_sha256=sha256(metadata_path), experiment_sha256=sha256(manifest_path))


class JerseyOCR:
    scale = 3

    def __init__(self):
        import rapidocr

        self.settings = {'Global.text_score': .30, 'Global.use_cls': False, 'Global.log_level': 'error',
                         'EngineConfig.onnxruntime.intra_op_num_threads': 2,
                         'EngineConfig.onnxruntime.inter_op_num_threads': 1}
        self.engine = rapidocr.RapidOCR(params=self.settings)
        model_dir = Path(rapidocr.__file__).parent / 'models'
        self.provenance = dict(name='RapidOCR PP-OCRv4', runtime='ONNX Runtime CPU', params=self.settings,
                               crop_resize=self.scale, model_sha256={p.name: sha256(p) for p in sorted(model_dir.glob('*.onnx'))},
                               versions={p: importlib.metadata.version(p) for p in ('rapidocr', 'onnxruntime', 'opencv-python')})

    def detect(self, crop):
        upscaled = cv2.resize(crop, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_CUBIC)
        result = self.engine(upscaled)
        if result.boxes is None:
            return []
        return [dict(text=text.strip(), score=float(score), polygon=(box / self.scale).tolist())
                for box, text, score in zip(result.boxes, result.txts, result.scores, strict=True)]


def decoded_frames(path, expected):
    cap = cv2.VideoCapture(str(path))
    try:
        for index in range(expected):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f'Video decode stopped at frame {index}: {path}')
            yield index, image
        if cap.read()[0]:
            raise ValueError(f'Unexpected extra video frames: {path}')
    finally:
        cap.release()


def estimate_torso_bounds(video, frames, segments, weights):
    """Attach temporary shoulder-to-hip bounds to matched player observations."""
    import torch
    from ultralytics import YOLO

    from .pose_cache_cli import match_poses

    torch.set_num_threads(2)
    model = YOLO(str(weights))
    if model.task != 'pose':
        raise ValueError('Expected pose model weights')
    scheduled = defaultdict(list)
    for segment in segments:
        for index, row in segment['observations']:
            scheduled[index].append(frames[index]['tracks'][row])
    count = 0
    for index, image in decoded_frames(video, len(frames)):
        people = scheduled.get(index)
        if not people:
            continue
        result = model.predict(image, imgsz=960, device='cpu', verbose=False)[0]
        poses = match_poses(people, result.boxes.xyxy.cpu().numpy(), result.keypoints.data.cpu().numpy())
        by_id = {person['track_id']: person for person in people}
        for pose in poses:
            points = np.asarray(pose['keypoints_xy_conf'])[[5, 6, 11, 12]]
            if np.min(points[:, 2]) < .35:
                continue
            row = by_id[pose['track_id']]
            x1, y1, x2, y2 = row['bbox_xyxy']
            top, bottom = points[:2, 1].mean(), points[2:, 1].mean()
            if not .16*(y2-y1) <= bottom-top <= .65*(y2-y1):
                continue
            pad_x, pad_y = .12*(x2-x1), .10*(bottom-top)
            left = max(x1, points[:, 0].min()-pad_x)
            right = min(x2, points[:, 0].max()+pad_x)
            if right-left >= 18 and bottom-top+2*pad_y >= 20:
                row['_jersey_pose_bounds'] = [left, max(y1, top-pad_y), right, min(y2, bottom+pad_y)]
                count += 1
        if index % 50 == 0:
            print(f'{video.stem}: pose crops through frame {index}/{len(frames)}', flush=True)
    return count


def sample_crops(video, frames, segments, fps, config):
    schedule = defaultdict(list)
    spacing = max(1, round(config.sample_spacing_s * fps))
    for segment in segments:
        first = segment['observations'][0][0]
        for index, row_index in segment['observations']:
            schedule[index].append((segment['segment'], row_index, (index - first) // spacing))
    best = defaultdict(dict)
    for index, image in decoded_frames(video, len(frames)):
        for segment_id, row_index, bucket in schedule[index]:
            candidate = torso_crop(image, frames[index]['tracks'][row_index])
            if candidate is None:
                continue
            current = best[segment_id].get(bucket)
            if current is None or candidate[-1] > current[2][-1]:
                color = torso_color(image, frames[index]['tracks'][row_index], TEAM_COLOR_CONFIG)
                best[segment_id][bucket] = index, row_index, candidate, color
        if index % 250 == 0:
            print(f'{video.stem}: sampled source frame {index}/{len(frames)}', flush=True)
    for segment_id, buckets in sorted(best.items()):
        items = list(buckets.values())
        indices = np.linspace(0, len(items) - 1, min(len(items), config.maximum_samples), dtype=int)
        for index in indices:
            yield segment_id, items[index]


def crop_evidence(directory, filename, candidate, detections, index, row, color, fps):
    crop, mask, box, quality = candidate
    path = directory / filename
    if not cv2.imwrite(str(path), crop):
        raise OSError(f'Could not save jersey crop: {path}')
    return dict(frame_idx=index, timestamp_s=index / fps, track_row=row, crop_box_xyxy=box,
                crop=f'{directory.name}/{filename}', crop_sha256=sha256(path), crop_quality=quality,
                torso_lab=color, detections=detections, read=read_number(detections, mask))


def collect_evidence(video, frames, segments, fps, config, ocr, directory):
    directory.mkdir()
    samples = defaultdict(list)
    for count, (segment, (index, row, candidate, color)) in enumerate(
            sample_crops(video, frames, segments, fps, config), 1):
        samples[segment].append(crop_evidence(directory, f'{segment:04d}-{index:06d}.jpg', candidate,
                                              ocr.detect(candidate[0]), index, row, color, fps))
        if count % 100 == 0:
            print(f'{video.stem}: ran OCR on {count} crops', flush=True)
    return dict(samples)


def followup_schedule(segments, decisions, samples, fps, config):
    """Try eight additional frames near a strong read with matching weaker evidence."""
    schedule = defaultdict(list)
    stride = max(1, round(config.sample_spacing_s * fps / 2))
    for segment, decision in zip(segments, decisions, strict=True):
        support = decision['support_frames']
        if decision['status'] != 'insufficient_reads' or len(support) != 1:
            continue
        number, indices = next(iter(support.items()))
        if len(indices) != 1:
            continue
        segment_id = segment['segment']
        seen = {item['frame_idx']: item['read'] for item in samples.get(segment_id, [])}
        if not any(read and read['number'] == number and config.corroboration_score <= read['score'] < config.minimum_score
                   for read in seen.values()):
            continue
        anchor = indices[0]
        observations = dict(segment['observations'])
        for delta in (-4, -3, -2, -1, 1, 2, 3, 4):
            index = anchor + delta * stride
            if index in observations and index not in seen:
                schedule[index].append((segment_id, observations[index]))
    return schedule


def collect_followup(video, frames, schedule, samples, fps, ocr, directory):
    count = 0
    for index, image in decoded_frames(video, len(frames)):
        for segment_id, row_index in schedule.get(index, []):
            row = frames[index]['tracks'][row_index]
            candidate = torso_crop(image, row)
            if candidate is None:
                continue
            color = torso_color(image, row, TEAM_COLOR_CONFIG)
            samples[segment_id].append(crop_evidence(directory, f'followup-{segment_id:04d}-{index:06d}.jpg',
                                                      candidate, ocr.detect(candidate[0]), index, row_index, color, fps))
            count += 1
    return count


def render_preview(video, frames, info, path):
    import imageio_ffmpeg

    from .identity_presentation import text

    width = min(1280, info['width']) // 2 * 2
    height = round(info['height'] * width / info['width'] / 2) * 2
    sx, sy = width / info['width'], height / info['height']
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
               '-s', f'{width}x{height}', '-r', str(info['fps']), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
               '-crf', '19', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for index, image in decoded_frames(video, len(frames)):
            canvas = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            for row in frames[index]['tracks']:
                number = row['jersey_number']
                if number is None:
                    continue
                x, y = row['bbox_xyxy'][:2]
                caption = f'#{number}' if row['jersey_player_id'] else f'#{number} ?'
                text(canvas, caption, (max(0, round(x * sx)), max(20, round(y * sy) - 4)), .67)
            encoder.stdin.write(canvas.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Could not encode jersey preview')
    for _ in decoded_frames(path, len(frames)):
        pass


def run(args):
    cv2.setNumThreads(2)
    config = JerseyConfig(minimum_score=args.minimum_score, minimum_reads=args.minimum_reads,
                          scan_unclassified=getattr(args, 'scan_unclassified', False))
    started = time.perf_counter()
    video, output = args.video.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    info = video_info(video)
    fps = info['fps']
    frames, source = load_source(args.source, video, info)
    segments = player_segments(frames, fps, config)
    scope = f'{video.stem}-{info["sha256"][:12]}'
    pose_weights = getattr(args, 'pose_weights', None)
    if pose_weights and args.reuse_evidence:
        raise ValueError('Pose-crop experiments require fresh OCR evidence')
    reused = None
    if args.reuse_evidence:
        previous = json.loads((args.reuse_evidence/'experiment.json').read_text(encoding='utf8'))
        prior_clip = args.reuse_evidence/video.stem
        metadata = json.loads((prior_clip/'metadata.json').read_text(encoding='utf8'))
        prior_evidence = prior_clip/'jersey_evidence.json'
        if (previous.get('status') != 'complete' or previous.get('automatic_only') is not True
                or previous.get('manual_labels_used') is not False or metadata.get('status') != 'complete'
                or metadata.get('source') != source or metadata.get('video') != info
                or metadata['artifacts_sha256']['jersey_evidence.json'] != sha256(prior_evidence)
                or previous['configuration'].get('scan_unclassified', False) != config.scan_unclassified
                or previous.get('pose_crops') is not None
                or any(previous['configuration'].get(key) != getattr(config, key)
                       for key in ('sample_spacing_s', 'maximum_samples', 'track_gap_s'))):
            raise ValueError('Saved OCR evidence must match the video, tracks, and sampling settings')
        reused = json.loads(prior_evidence.read_text(encoding='utf8'))
        model = previous['model']
    else:
        ocr = JerseyOCR()
        model = ocr.provenance
    output.mkdir(parents=True, exist_ok=False)
    clip = output / video.stem
    clip.mkdir()
    manifest = dict(status='running', automatic_only=True, manual_labels_used=False, offline_processing=True,
                    identity_scope=scope, video=str(video), configuration=asdict(config),
                    team_color_configuration=TEAM_COLOR_CONFIG, model=model)
    write_json(output / 'experiment.json', manifest)
    if pose_weights:
        manifest['pose_crops'] = dict(weights_sha256=sha256(pose_weights),
                                      matched_observations=estimate_torso_bounds(video, frames, segments, pose_weights),
                                      imgsz=960, ultralytics=importlib.metadata.version('ultralytics'))
    if reused is None:
        raw_samples = collect_evidence(video, frames, segments, fps, config, ocr, clip / 'crops')
    else:
        raw_samples = {int(key): value for key, value in reused.get('raw_samples', reused['samples']).items()}
        manifest['reused_ocr_sha256'] = sha256(prior_evidence)
        (clip/'crops').mkdir()
        for segment_samples in raw_samples.values():
            for sample in segment_samples:
                path = (prior_clip/sample['crop']).resolve()
                if path.parent != (prior_clip/'crops').resolve() or sha256(path) != sample['crop_sha256']:
                    raise ValueError('Saved jersey crop does not match the evidence')
                shutil.copyfile(path, clip/'crops'/path.name)
    segments, samples = split_edge_interruptions(frames, segments, raw_samples, info['width'])
    segments, samples = split_uniform_changes(frames, segments, samples)
    decisions = resolve_segments(frames, segments, samples, scope, fps, config)
    schedule = followup_schedule(segments, decisions, samples, fps, config)
    followup_count = 0
    if schedule:
        if reused is not None:
            ocr = JerseyOCR()
            if ocr.provenance != model:
                raise ValueError('The follow-up OCR model must match the saved evidence')
        followup_count = collect_followup(video, frames, schedule, samples, fps, ocr, clip/'crops')
        decisions = resolve_segments(frames, segments, samples, scope, fps, config)
    for frame in frames:
        for row in frame['tracks']:
            row.pop('_jersey_pose_bounds', None)
    enriched = list(apply_decisions(frames, segments, decisions))
    with (clip / 'frames.jsonl').open('w', encoding='utf8') as stream:
        for frame in enriched:
            stream.write(json.dumps(frame, allow_nan=False) + '\n')
    write_json(clip / 'jersey_evidence.json', dict(segments=decisions, samples=samples, raw_samples=raw_samples))
    if args.preview:
        render_preview(video, enriched, info, clip / 'annotated.mp4')
    identities = Counter(d['jersey_player_id'] for d in decisions if d['jersey_player_id'] is not None)
    counts = dict(segments=len(segments), segment_status=dict(Counter(d['status'] for d in decisions)),
                  sampled_crops=sum(map(len, raw_samples.values())) + followup_count, jersey_player_ids=len(identities),
                  linked_groups={key: count for key, count in identities.items() if count > 1})
    write_json(clip / 'metadata.json', dict(status='complete', video=info, source=source, counts=counts,
               artifacts_sha256={p.name: sha256(p) for p in sorted(clip.iterdir()) if p.is_file()}))
    manifest.update(status='complete', clips={video.stem: counts}, elapsed_s=time.perf_counter() - started)
    complete = output / 'experiment.complete.json'
    write_json(complete, manifest)
    complete.replace(output / 'experiment.json')
    print(json.dumps(counts, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path, help='Completed automatic roles/teams or fusion run root')
    parser.add_argument('--video', required=True, type=Path, help='Original source MP4')
    parser.add_argument('--output', required=True, type=Path, help='New run directory')
    parser.add_argument('--minimum-score', type=float, default=JerseyConfig.minimum_score)
    parser.add_argument('--minimum-reads', type=int, default=JerseyConfig.minimum_reads)
    parser.add_argument('--preview', action='store_true', help='Also render a review MP4 with assigned jersey labels')
    parser.add_argument('--reuse-evidence', type=Path, help='Reuse crops and OCR from a matching completed jersey run')
    parser.add_argument('--pose-weights', type=Path, help='Compare pose-guided torso crops using local YOLO pose weights')
    parser.add_argument('--scan-unclassified', action='store_true',
                        help='Collect tentative OCR evidence for unclassified on-court tracks')
    args = parser.parse_args()
    if not 0 < args.minimum_score <= 1 or args.minimum_reads < 2:
        parser.error('Use a score in (0, 1] and at least two reads')
    run(args)


if __name__ == '__main__':
    main()
