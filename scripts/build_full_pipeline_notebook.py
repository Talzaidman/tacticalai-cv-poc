"""Build the single-video Colab driver for the automatic POC pipeline."""
import json
import argparse
import hashlib
from pathlib import Path


def cell(kind, source):
    value = {"cell_type": kind, "metadata": {}, "source": source.strip().splitlines(True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


cells = [
    cell("markdown", r"""
# TacticalAI unified automatic pipeline - configurable video

Set `CLIP_NAME` once, select a Colab GPU runtime, and run all cells. The notebook
never loads manual roles, calibration, identity corrections, or measurements.
Outputs persist under `MyDrive/TacticalAI/outputs/unified-<clip>-<timestamp>/`.

Stages: TrackTrack person tracking with ReID and sparse-optical-flow GMC, automatic
KaliCalib court estimation, visible-person court projection, segmentation silhouettes,
automatic role/team hypotheses, SAM 3 basketball detection/tracking, wrist-aware
holder estimation, sparse SAM 3 hoop and backboard detection with full-rate
refinement around possible shots, and one final
annotated MP4 with inferred passes and shots plus JSONL/CSV/runtime metadata.
`basket_hardware` in `frames.jsonl`
holds measured image-space boxes and clip-local, same-class track IDs.
`basket_hardware_sampled` indicates whether SAM 3 was run on a frame.
IDs can restart after missed frames.
Unknown measurements remain null.

Ball holder/controller is a temporal wrist/body-proximity estimate, not verified
possession. Only observed SAM 3 ball measurements can establish or change a holder.
Airborne ball image coordinates are never projected through the floor homography.
Track IDs/person hypotheses are not verified roster identities.
Dashed magenta lines connect an inferred shooter to the matched basket on the
mini-map. `shot_events.json` records possible hoop/backboard contacts, last-holder
evidence and unknowns. Contact and shooter are inferred offline, and outcome is unknown.
"""),
    cell("code", r"""
from google.colab import drive, userdata
from pathlib import Path
from datetime import datetime
import hashlib, json, os, shutil, subprocess, sys, zipfile

def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

PIPELINE_DRIVER_SHA256 = '__PIPELINE_DRIVER_SHA256__'
cli_run = globals().get('CLI_RUN')
if not cli_run:
    drive.mount('/content/drive')
ROOT = Path('/content/drive/MyDrive/TacticalAI')
VIDEO_ROOT = ROOT / 'data/raw'
CLIP_NAME = 'attack_clip2'  # Validate on this 7-second clip, then switch to 'galil_elion_offense_30s'.
if cli_run:
    CLIP_NAME = cli_run['clip']
SHOT_MAX_HOLDER_AGE_S = 1.8  # Seconds from last measured control to possible basket contact.
HOOP_STRIDE = 5  # Use 1 for the full-rate boxes-only reference.
BACKBOARD_CALIBRATION = bool(cli_run.get('backboard_calibration', False)) if cli_run else False
VIDEO = VIDEO_ROOT / f'{CLIP_NAME}.mp4'
ARCHIVE = ROOT / 'code/tacticalai-source-adaptive-hoop.zip'
if cli_run:
    ARCHIVE = Path('/content/tacticalai-source.zip')
MODEL_ROOT = ROOT / 'models'
assert VIDEO.is_file(), VIDEO

required_source = {f'src/tacticalai/{name}'
                   for name in ('sam3_hoop_cli.py', 'hoop_sampling.py', 'hoop_tracking.py', 'shot_events.py',
                                'jersey.py', 'jersey_cli.py', 'scene_review_cli.py', 'scene_review.html')}
archive_candidates = (ARCHIVE,)

def current_archive():
    for path in archive_candidates:
        try:
            with zipfile.ZipFile(path) as archive:
                if required_source.issubset(archive.namelist()):
                    return path
        except (OSError, zipfile.BadZipFile):
            continue
    return None

source_archive = current_archive()
if source_archive is None and not cli_run:
    print('Source archive missing or outdated in the current Drive mount. Refreshing the mount.')
    drive.mount('/content/drive', force_remount=True)
    source_archive = current_archive()
if source_archive is None:
    raise RuntimeError(f'Could not find the adaptive hoop source ZIP at {ARCHIVE}. '
                       'Check that Colab mounted the Google account containing TacticalAI.')
print('Using source archive:', source_archive.name)

source_hash = sha256(source_archive)
video_hash = sha256(VIDEO)

def stage_fingerprint(name, command, upstream):
    return compute_stage_fingerprint(name, command, upstream, source_hash, video_hash)

if cli_run:
    if source_hash != cli_run['source_sha256']:
        raise RuntimeError('Uploaded source archive hash mismatch')
    print(f'Input SHA-256: {video_hash}', flush=True)

WORK = Path('/content/tacticalai')
if WORK.exists(): shutil.rmtree(WORK)
WORK.mkdir()
subprocess.run(['unzip', '-q', '-o', str(source_archive), '-d', str(WORK)], check=True)
os.chdir(WORK)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-build-isolation', '-e', '.[roles,jersey]'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.24.1', 'accelerate'], check=True)

import torch, ultralytics
from ultralytics import YOLO
from tacticalai.stage_cache import (record_stage_fingerprint, stage_complete,
                                    stage_fingerprint as compute_stage_fingerprint)
assert torch.cuda.is_available(), 'Select a Colab GPU runtime before Run all'
print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__, '| ultralytics', ultralytics.__version__)
MODEL_ROOT.mkdir(parents=True, exist_ok=True)
for name in ('yolo26s.pt','yolo26n-cls.pt','yolo26s-seg.pt','yolo26n-pose.pt'):
    destination = MODEL_ROOT/name
    if not destination.is_file():
        print('Downloading official Ultralytics weight:', name)
        loaded = YOLO(name)
        source = Path(loaded.ckpt_path)
        shutil.copyfile(source, destination)
    assert destination.is_file() and destination.stat().st_size > 100_000, destination

HOOP_STAGE = f'sam3-hoop-boxes-stride-{HOOP_STRIDE}'
FINAL_STAGE = f'06-final-shots-boxes-stride-{HOOP_STRIDE}'
if SHOT_MAX_HOLDER_AGE_S != 1.8:
    FINAL_STAGE += f'-holder-{SHOT_MAX_HOLDER_AGE_S}s'
if BACKBOARD_CALIBRATION:
    FINAL_STAGE += '-backboard-calibration'
output_root = ROOT / 'outputs'
output_root.mkdir(parents=True, exist_ok=True)
run_config = dict(clip=CLIP_NAME, source_sha256=source_hash, video_sha256=video_hash,
                  hoop_stride=HOOP_STRIDE, shot_max_holder_age_s=SHOT_MAX_HOLDER_AGE_S,
                  backboard_calibration=BACKBOARD_CALIBRATION,
                  pipeline_driver_sha256=PIPELINE_DRIVER_SHA256,
                  runtime=dict(torch=torch.__version__, ultralytics=ultralytics.__version__,
                               gpu=torch.cuda.get_device_name(0)),
                  model_sha256s={name: sha256(MODEL_ROOT/name) for name in
                                 ('yolo26s.pt', 'yolo26n-cls.pt', 'yolo26s-seg.pt',
                                  'yolo26n-pose.pt')})
run_config_hash = hashlib.sha256(json.dumps(
    run_config, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()

def matching_run_config(path):
    try:
        return json.loads((path/'run-config.json').read_text()).get('fingerprint') == run_config_hash
    except (OSError, ValueError):
        return False

candidates = [] if cli_run else [
    path for path in sorted(output_root.glob(f'unified-{CLIP_NAME}-*'), reverse=True)
    if matching_run_config(path)]
RUN = candidates[0] if candidates else None
if RUN is None:
    run_id = cli_run['id'] if cli_run else datetime.now().strftime('%Y%m%d-%H%M%S')
    RUN = output_root / f'unified-{CLIP_NAME}-{run_id}'
    RUN.mkdir()
    print('Starting persistent output:', RUN)
else:
    print('Resuming persistent output:', RUN)
(RUN/'run-config.json').write_text(json.dumps(
    dict(fingerprint=run_config_hash, config=run_config), indent=2))

if cli_run:
    HF_TOKEN = os.environ.get('HF_TOKEN')
    (RUN/'run-inputs.json').write_text(json.dumps(dict(
        source_sha256=source_hash, video_sha256=video_hash, clip=CLIP_NAME,
        hoop_stride=HOOP_STRIDE, shot_max_holder_age_s=SHOT_MAX_HOLDER_AGE_S,
        backboard_calibration=BACKBOARD_CALIBRATION,
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
        ultralytics=ultralytics.__version__,
    ), indent=2))
else:
    try:
        HF_TOKEN = userdata.get('HF_TOKEN')
    except Exception:
        HF_TOKEN = None
if not HF_TOKEN:
    from getpass import getpass
    HF_TOKEN = getpass('Hugging Face read token for facebook/sam3 (hidden): ').strip()
if not HF_TOKEN:
    raise RuntimeError('HF_TOKEN is required for SAM 3')
os.environ['HF_TOKEN'] = HF_TOKEN

def run_stage(name, cmd):
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding='utf-8', errors='replace',
                          env={**os.environ, 'PYTHONUNBUFFERED': '1'}) as process:
        try:
            for line in process.stdout:
                print(line.replace(HF_TOKEN, '[REDACTED]'), end='', flush=True)
        except KeyboardInterrupt:
            process.terminate()
            raise
        if process.wait():
            raise RuntimeError(f'{name} failed with exit code {process.returncode}')
"""),
    cell("code", r"""
# Stage 1: fresh automatic tracks, camera/court, and projection.
foundation = RUN / '01-foundation'
cmd = [sys.executable, '-m', 'tacticalai.ball_cli',
       '--videos', str(VIDEO_ROOT), '--clips', CLIP_NAME, '--output', str(foundation),
       '--skip-ball',
       '--person-model', str(MODEL_ROOT/'yolo26s.pt'), '--person-tracker', 'tracktrack',
       '--person-reid', '--reid-model', str(MODEL_ROOT/'yolo26n-cls.pt'),
       '--person-imgsz', '640', '--person-conf', '0.20', '--person-iou', '0.70',
       '--person-track-high-thresh', '0.35', '--person-track-low-thresh', '0.15',
       '--person-new-track-thresh', '0.35', '--person-min-track-len', '2',
       '--person-track-buffer', '50',
       '--device', '0', '--imgsz', '1280', '--tiles', '--person-crops',
       '--automatic-court', '--court-models', str(MODEL_ROOT/'kalicalib')]
foundation_fp = stage_fingerprint('foundation', cmd, {})
if stage_complete(foundation, foundation_fp):
    print('Reusing completed foundation stage')
else:
    run_stage('Foundation', cmd)
    record_stage_fingerprint(foundation, foundation_fp)
print(json.loads((foundation/'experiment.json').read_text())['status'])
"""),
    cell("code", r"""
# Stage 2: fresh person segmentation; one-to-one mask/track association.
segmented = RUN / '02-segmented'
cmd = [sys.executable, '-m', 'tacticalai.silhouette_presentation',
       '--source', str(foundation), '--output', str(segmented),
       '--model', str(MODEL_ROOT/'yolo26s-seg.pt'), '--device', '0',
       '--videos', str(VIDEO_ROOT), '--clips', CLIP_NAME, '--cache-only']
segmented_fp = stage_fingerprint('segmentation', cmd, {'foundation': foundation_fp})
if stage_complete(segmented, segmented_fp):
    print('Reusing completed segmentation stage')
else:
    run_stage('Segmentation', cmd)
    record_stage_fingerprint(segmented, segmented_fp)
print(json.loads((segmented/'experiment.json').read_text())['status'])
"""),
    cell("code", r"""
# Stage 3: automatic generic-CLIP role hypotheses and anonymous team colors.
roles = RUN / '03-roles-teams'
cmd = [sys.executable, '-m', 'tacticalai.role_team_cli',
       '--source', str(segmented), '--videos', str(VIDEO_ROOT), '--clips', CLIP_NAME,
       '--config', 'configs/role_team.json', '--model-cache', str(MODEL_ROOT/'role-clip'),
       '--device', 'cuda:0', '--output', str(roles)]
roles_fp = stage_fingerprint('roles-teams', cmd, {'segmentation': segmented_fp})
if not stage_complete(roles, roles_fp):
    if roles.exists():
        shutil.rmtree(roles)
    run_stage('Role/team', cmd)
    record_stage_fingerprint(roles, roles_fp)
else:
    print('Reusing completed role/team stage')
print(json.loads((roles/'experiment.json').read_text())['status'])
"""),
    cell("code", r"""
# Stage 4: SAM 3 basketball detection and native video tracking.
sam3_ball = RUN / '04-sam3-ball'
cmd = [sys.executable, '-m', 'tacticalai.sam3_ball_cli',
       '--videos', str(VIDEO_ROOT), '--clips', CLIP_NAME, '--output', str(sam3_ball),
       '--prompt', 'basketball']
sam3_ball_fp = stage_fingerprint('sam3-ball', cmd, {})
if not stage_complete(sam3_ball, sam3_ball_fp):
    if sam3_ball.exists():
        shutil.rmtree(sam3_ball)
    run_stage('SAM 3', cmd)
    record_stage_fingerprint(sam3_ball, sam3_ball_fp)
else:
    print('Reusing completed SAM 3 stage')
print(json.loads((sam3_ball/'experiment.json').read_text())['status'])
"""),
    cell("code", r"""
# Stage 5: pose keypoints near the ball for conservative wrist/body association.
poses = RUN / '05-ball-poses'
cmd = [sys.executable, '-m', 'tacticalai.pose_cache_cli',
       '--people-results', str(roles), '--ball-results', str(sam3_ball),
       '--ball-prefix', 'SAM3-Native', '--videos', str(VIDEO_ROOT), '--clips', CLIP_NAME,
       '--model', str(MODEL_ROOT/'yolo26n-pose.pt'), '--device', '0', '--output', str(poses)]
poses_fp = stage_fingerprint('ball-poses', cmd,
                             {'roles': roles_fp, 'sam3_ball': sam3_ball_fp})
if not stage_complete(poses, poses_fp):
    if poses.exists():
        shutil.rmtree(poses)
    run_stage('Pose', cmd)
    record_stage_fingerprint(poses, poses_fp)
else:
    print('Reusing completed pose stage')
print(json.loads((poses/'experiment.json').read_text())['status'])
"""),
    cell("code", r"""
# Detect coarse basket boxes and fill in frames around possible approaches.
hoop_root = RUN / HOOP_STAGE
hoop = hoop_root / CLIP_NAME
cmd = [sys.executable, '-u', '-m', 'tacticalai.sam3_hoop_cli',
       '--source', str(VIDEO), '--output', str(hoop),
       '--sample-stride', str(HOOP_STRIDE), '--boxes-only',
       '--prompts', 'basketball hoop', 'basketball backboard']
if HOOP_STRIDE > 1:
    cmd.extend(['--ball-results', str(sam3_ball)])
hoop_fp = stage_fingerprint('sam3-hoop', cmd,
                            {'sam3_ball': sam3_ball_fp} if HOOP_STRIDE > 1 else {})
if not stage_complete(hoop, hoop_fp):
    run_stage('SAM 3 hardware detection', cmd)
    record_stage_fingerprint(hoop, hoop_fp)
else:
    print('Reusing completed SAM 3 hardware detection stage')
print((hoop/'summary.json').read_text())
"""),
    cell("code", r"""
# Stage 6: combine people, ball, holder estimates and hardware tracks, and infer passes/shots.
final = RUN / FINAL_STAGE
cmd = [sys.executable, '-m', 'tacticalai.ball_fusion_cli',
       '--people-results', str(roles), '--ball-results', str(sam3_ball),
       '--ball-prefix', 'SAM3-Native', '--pose-results', str(poses),
       '--hoop-results', str(hoop_root),
       '--shot-max-holder-age-s', str(SHOT_MAX_HOLDER_AGE_S),
       '--videos', str(VIDEO_ROOT), '--clips', CLIP_NAME, '--output', str(final),
       '--association', 'temporal', '--player-presentation', 'silhouettes',
       *(['--backboard-calibration'] if BACKBOARD_CALIBRATION else [])]
final_fp = stage_fingerprint('fusion', cmd, {'roles': roles_fp, 'sam3_ball': sam3_ball_fp,
                                             'poses': poses_fp, 'hoop': hoop_fp})
if not stage_complete(final, final_fp):
    if final.exists():
        shutil.rmtree(final)
    run_stage('Fusion', cmd)
    record_stage_fingerprint(final, final_fp)
else:
    print('Reusing completed fusion stage')
print(json.loads((final/'experiment.json').read_text())['status'])
"""),
    cell("code", r"""
# Stage 7: resolve jersey identity across track segments with edge and uniform boundaries.
# A bounded follow-up OCR scan checks promising reads before exporting the scene review.
jerseys = RUN / '07-jerseys'
cmd = [sys.executable, '-m', 'tacticalai.jersey_cli', '--source', str(final),
       '--video', str(VIDEO), '--output', str(jerseys)]
jersey_fp = stage_fingerprint('jerseys', cmd, {'fusion': final_fp})
if not stage_complete(jerseys, jersey_fp):
    if jerseys.exists():
        shutil.rmtree(jerseys)
    run_stage('Jerseys', cmd)
    record_stage_fingerprint(jerseys, jersey_fp)

scene_review = RUN / '08-scene-review'
cmd = [sys.executable, '-m', 'tacticalai.scene_review_cli', '--run', str(final),
       '--video', str(VIDEO), '--jersey-run', str(jerseys), '--output', str(scene_review),
       '--title', CLIP_NAME]
review_fp = stage_fingerprint('scene-review', cmd, {'fusion': final_fp, 'jerseys': jersey_fp})
if not stage_complete(scene_review, review_fp):
    if scene_review.exists():
        shutil.rmtree(scene_review)
    run_stage('Scene review', cmd)
    (scene_review/'experiment.json').write_text(json.dumps({'status': 'complete'}))
    record_stage_fingerprint(scene_review, review_fp)
"""),
    cell("code", r"""
# Validate required artifacts and display the final native-controls video.
from IPython.display import Video, display
clip_output = final/CLIP_NAME
required = [final/'experiment.json', clip_output/'metadata.json', clip_output/'frames.jsonl',
            clip_output/'ball_possession.csv', clip_output/'annotated.mp4', clip_output/'shot_events.json',
            clip_output/'pass_events.json',
            jerseys/'experiment.json', jerseys/CLIP_NAME/'metadata.json',
            jerseys/CLIP_NAME/'frames.jsonl', jerseys/CLIP_NAME/'jersey_evidence.json',
            scene_review/'index.html', scene_review/f'broadcast{VIDEO.suffix.lower()}']
if BACKBOARD_CALIBRATION:
    required.append(clip_output/'backboard_calibration.json')
for path in required:
    assert path.is_file() and path.stat().st_size > 0, path
manifest = json.loads((final/'experiment.json').read_text())
metadata = json.loads((clip_output/'metadata.json').read_text())
assert manifest['status'] == metadata['status'] == 'complete'
assert metadata['annotated_frames_decoded'] == metadata['video']['frames']
summary = dict(run=str(RUN), video=metadata['video'], counts=metadata['counts'],
               jerseys=json.loads((jerseys/'experiment.json').read_text())['clips'][CLIP_NAME],
               processing_s=metadata['processing_s'], limitations=manifest['limitations'])
(RUN/'run-summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
if cli_run:
    with zipfile.ZipFile('/content/tacticalai-results.zip', 'w', zipfile.ZIP_DEFLATED) as bundle:
        crops = sorted((jerseys/CLIP_NAME/'crops').glob('*.jpg')) + sorted((scene_review/'jersey-crops').glob('*.jpg'))
        for path in [*required, *crops, RUN/'run-inputs.json', RUN/'run-summary.json']:
            bundle.write(path, path.relative_to(RUN))
else:
    display(Video(str(clip_output/'annotated.mp4'), embed=True, width=960, html_attributes='controls'))
""")
]

driver_source = '\n'.join(''.join(item['source']) for item in cells
                          if item['cell_type'] == 'code')
driver_hash = hashlib.sha256(driver_source.replace(
    '__PIPELINE_DRIVER_SHA256__', '').encode('utf-8')).hexdigest()
for item in cells:
    if item['cell_type'] == 'code':
        source = ''.join(item['source']).replace('__PIPELINE_DRIVER_SHA256__', driver_hash)
        item['source'] = source.splitlines(True)

notebook = {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "accelerator": "GPU"}, "cells": cells}
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cli-driver', type=Path)
    parser.add_argument('--clip')
    parser.add_argument('--run-id')
    parser.add_argument('--source-sha256')
    parser.add_argument('--backboard-calibration', action='store_true')
    args = parser.parse_args()
    if args.cli_driver is None:
        Path('notebooks/colab_full_pipeline.ipynb').write_text(
            json.dumps(notebook, indent=1), encoding='utf8')
        return
    if not all((args.clip, args.run_id, args.source_sha256)):
        parser.error('--cli-driver requires --clip, --run-id and --source-sha256')
    config = dict(clip=args.clip, id=args.run_id, source_sha256=args.source_sha256,
                  backboard_calibration=args.backboard_calibration)
    bootstrap = """from pathlib import Path
import os
token_file = Path('/content/tacticalai-hf-token')
try:
    os.environ['HF_TOKEN'] = token_file.read_text(encoding='utf-8').strip()
finally:
    token_file.unlink(missing_ok=True)
"""
    source = '\n\n'.join(''.join(item['source']) for item in cells if item['cell_type'] == 'code')
    script = f'CLI_RUN = {config!r}\n{bootstrap}\n{source}\n'
    compile(script, str(args.cli_driver), 'exec')
    args.cli_driver.write_text(script, encoding='utf-8')


if __name__ == '__main__':
    main()
