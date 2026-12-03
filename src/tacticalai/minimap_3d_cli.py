"""Render a 3D minimap MP4 from a completed automatic run and its source video."""

import argparse
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import cv2
import imageio_ffmpeg

from .calibration_cli import video_info
from .export import sha256, write_json
from .minimap_3d import COURT, HEIGHT, TRAIL_SECONDS, WIDTH, CourtRenderer, replay_frame


def load_replay(run_root, video, start, end):
    manifest_path = run_root/'experiment.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    if (manifest.get('status') != 'complete' or manifest.get('automatic_only') is not True
            or manifest.get('manual_labels_used') is not False):
        raise ValueError('The source must be a completed automatic run without manual labels')
    frames_path = run_root/video.stem/'frames.jsonl'
    metadata_path = frames_path.with_name('metadata.json')
    metadata = json.loads(metadata_path.read_text(encoding='utf8'))
    info = video_info(video)
    if metadata.get('status') != 'complete' or metadata.get('video') != info:
        raise ValueError('Source video does not match the completed clip metadata')
    digest = sha256(frames_path)
    if metadata.get('artifacts_sha256', {}).get('frames.jsonl') != digest:
        raise ValueError('Source frame export does not match the completed clip metadata')
    fps = info['fps']
    if fps <= 0:
        raise ValueError('Source video has no valid frame rate')
    first = round(start*fps)
    stop = info['frames'] if end is None else round(end*fps)
    if not 0 <= first < stop <= info['frames']:
        raise ValueError('Requested time range must span at least one frame within the source')
    frames = []
    count = 0
    with frames_path.open(encoding='utf8') as stream:
        for index, line in enumerate(stream):
            count += 1
            row = json.loads(line)
            if row['frame_idx'] != index or not math.isclose(
                    row['timestamp_s'], index/fps, rel_tol=0, abs_tol=1e-6):
                raise ValueError(f'Source timeline does not match the video at frame {index}')
            if first <= index < stop:
                frames.append(replay_frame(row, (info['width'], info['height'])))
    if count != info['frames']:
        raise ValueError('Source frame export and video have different frame counts')
    evidence = dict(frames=str(frames_path.resolve()), frames_sha256=digest,
                    video=str(video.resolve()), video_info=info,
                    experiment_sha256=sha256(manifest_path), metadata_sha256=sha256(metadata_path))
    return info, first, frames, evidence


def render_video(video, info, first, frames, title, output):
    renderer = CourtRenderer(title, info['width'], info['height'], info['fps'])
    cap = cv2.VideoCapture(str(video))
    proc = None
    try:
        if not cap.isOpened() or (first and not cap.set(cv2.CAP_PROP_POS_FRAMES, first)):
            raise ValueError(f'Cannot seek to source frame {first}')
        proc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error',
            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{WIDTH}x{HEIGHT}',
            '-r', str(info['fps']), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
            '-preset', 'fast', '-crf', '17', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
            str(output/'replay.mp4')], stdin=subprocess.PIPE)
        poster_frame = round((len(frames)-1)*.19)
        candidates = [i for i, frame in enumerate(frames) if frame.controller is not None
                      and abs(i-poster_frame) <= .09*len(frames)]
        if candidates:
            poster_frame = min(candidates, key=lambda i: abs(i-poster_frame))
        for index, row in enumerate(frames):
            ok, raw = cap.read()
            if not ok:
                raise ValueError(f'Cannot decode source frame {first+index}')
            timestamp = (first+index)/info['fps']
            image = renderer.render(raw, row, index, len(frames), timestamp)
            proc.stdin.write(image.tobytes())
            if index == poster_frame:
                if not cv2.imwrite(str(output/'poster.jpg'), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                    raise RuntimeError('Could not save the demo poster')
            if (index+1) % 100 == 0 or index+1 == len(frames):
                print(f'Rendered {index+1}/{len(frames)} frames', flush=True)
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError('Video encoding failed')
    finally:
        cap.release()
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdin.close()
    return first+poster_frame


def verify_video(path, expected, fps):
    cap = cv2.VideoCapture(str(path))
    try:
        if (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (
                WIDTH, HEIGHT) or not math.isclose(cap.get(cv2.CAP_PROP_FPS), fps, abs_tol=.001):
            raise ValueError('Encoded video dimensions or frame rate differ from the render')
        decoded = 0
        while cap.grab():
            ok, _ = cap.retrieve()
            if not ok:
                raise ValueError(f'Cannot decode output frame {decoded}')
            decoded += 1
        if decoded != expected:
            raise ValueError(f'Expected {expected} output frames, decoded {decoded}')
    finally:
        cap.release()
    return decoded


def run(run_root, video, output, title, start=0., end=None):
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    if not math.isfinite(start) or start < 0 or (end is not None and not math.isfinite(end)):
        raise ValueError('Start and end must be finite, with a non-negative start')
    started = time.perf_counter()
    info, first, frames, evidence = load_replay(run_root, video, start, end)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.court-replay-', dir=output.parent) as temp:
        staging = Path(temp)/'result'
        staging.mkdir()
        poster_frame = render_video(video, info, first, frames, title, staging)
        decoded = verify_video(staging/'replay.mp4', len(frames), info['fps'])
        write_json(staging/'render.json', dict(
            status='complete', title=title, source=evidence, first_source_frame=first,
            last_source_frame=first+len(frames)-1, poster_source_frame=poster_frame,
            fps=info['fps'], width=WIDTH, height=HEIGHT, decoded_frames=decoded,
            frames_with_projected_tracks=sum(bool(frame.tracks) for frame in frames),
            frames_with_handler_hint=sum(frame.controller is not None for frame in frames),
            render_seconds=time.perf_counter()-started, neural_inference_rerun=False,
            automatic_only=True, court_m=COURT, trail_seconds=TRAIL_SECONDS,
            camera='Illustrative perspective camera with a top-down hold',
            camera_view='Estimated floor coverage from each frame’s cached image-to-court homography',
            frames_with_camera_view=sum(bool(frame.camera_view) for frame in frames),
            frames_with_unknown_camera_view=sum(frame.camera_view is None for frame in frames),
            orientation='Matches the 2D minimap: court +X right and +Y down in overhead view',
            coordinates='Cached minimap floor projections, or cached court XY when absent from schema',
            marker_height='Illustrative',
            handler_hint='Cached estimated control when its controller has a visible map track',
            ball_3d=None, accuracy_metrics=None,
            artifacts_sha256={name: sha256(staging/name) for name in ('replay.mp4', 'poster.jpg')}))
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Completed automatic run directory')
    parser.add_argument('--video', type=Path, required=True, help='Original video for the cached clip')
    parser.add_argument('--output', type=Path, required=True, help='New directory for replay artifacts')
    parser.add_argument('--title', required=True, help='Clip title displayed next to the replay')
    parser.add_argument('--start', type=float, default=0., help='Start in source seconds')
    parser.add_argument('--end', type=float, help='Exclusive end in source seconds')
    args = parser.parse_args()
    run(args.run, args.video, args.output, args.title, args.start, args.end)


if __name__ == '__main__':
    main()
