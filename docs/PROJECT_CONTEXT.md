# TacticalAI basketball CV POC

## Current handoff

Updated 5 December 2026. Start here when picking up this project in a fresh
session, checkout, or model. Read the repository's [AGENTS.md](../AGENTS.md)
before editing. Confirm the active branch and available artifacts locally.

- **Goal.** Evaluate whether broadcast basketball footage can produce useful,
  inspectable player and ball timelines for coaches. The two-clip feasibility
  study also helps the prospective team assess how to work together. The
  [original brief](POC_CV.pdf) defines the requested scope.
- **Integration.** `main` is canonical. The jersey OCR, shot-attribution and
  interactive review changes described below are on `feat/minimap-camera-view`.
  `player-reid` is a merged historical branch. See the
  [Git workflow and checkpoint index](GIT_WORKFLOW.md).
- **Implemented on the feature branch.** Automatic court calibration, person
  tracks and silhouettes, tentative roles and teams, ball and basket hardware
  tracks, inferred control/pass/shot events, clip-local jersey OCR, and synced
  broadcast/court review. Accuracy across clips, stable roster identity,
  reliable off-screen player trajectories, shot outcomes and tactical play
  recognition remain open.
- **Evidence.** A December Colab run on `attack_clip` produced fusion, jersey and
  scene artifacts. The newest OCR and review changes have CPU software checks
  and a local scene export using cached data. A fresh full GPU rerun of this
  revision and held-out accuracy evaluation are pending.
- **Next engineering step.** Preserve a runnable same-input baseline with
  configuration and hashes. Run the current pipeline on the short clips,
  validate retrieval, then evaluate one behavior at a time on annotated evidence.

## Brief and inputs

The brief requests two real possessions, court mapping, ball location, player
and referee differentiation, teams, player identification, continuity through
occlusion or camera changes, off-screen position estimates, and a moving
top-down court map. Expected deliverables are annotated video, a minimap,
frame/time-indexed JSON or CSV, processing time, and a summary of methods and
limitations. Pick-and-roll, layups and other tactical recognition are optional.
The brief gives qualitative success criteria and leaves numeric thresholds
and ground-truth annotations unspecified.

| Input | Verified original metadata | Development use |
| --- | --- | --- |
| `data/raw/attack_clip.mp4` | 640 × 360, 25 FPS, 150 frames, 6 s | Half-court sequence. Small ball and low-resolution jersey crops. |
| `data/raw/attack_clip2.mp4` | 1920 × 1080, 25 FPS, 175 frames, 7 s | Stronger broadcast pan, overlapping players and frame-edge transitions. |
| `data/raw/galil_elion_offense_30s.mp4` | 30-second development excerpt | Default input in the Windows Colab runner. |
| Numbered Beer Sheva clips and longer Galil footage under `data/` | Additional development footage | Use the exact source and metadata for each historical experiment. |

All three `data/raw/` files were present in the December workstation checkout.
A separate handoff on `main` (merge `2c36dad`) already tracks selected footage
through Git LFS and preserves selected run metadata and model provenance. Use
that handoff or authorized private storage for inputs. Feature checkouts can
have the same inputs locally as ignored files. Preserve originals and keep new
footage, weights, credentials, and bulk outputs out of commits. Check model,
dataset and footage permissions before commercial use or wider distribution.

## Code and data flow

The modular Python code lives in `src/tacticalai/`. Edit the unified workflow
in [the notebook generator](../scripts/build_full_pipeline_notebook.py) and
regenerate [the notebook](../notebooks/colab_full_pipeline.ipynb) when changing
its cells. [The baseline notebook](../notebooks/colab_baseline.ipynb) and
`tacticalai.cli` run the original YOLO26s COCO-person comparison with BoT-SORT
and TrackTrack. The unified workflow has its own tracker configuration.

| Stage | Entry point in `tacticalai` | Output and interpretation |
| --- | --- | --- |
| `01-foundation` | `ball_cli --skip-ball` | YOLO26s person tracks, automatic KaliCalib camera estimates and projected player floor points. The notebook configures TrackTrack with YOLO26n classifier ReID, a 50-frame buffer and 640 inference size. Read the generated tracker YAML for the resolved GMC and other tracker settings. |
| `02-segmented` | `silhouette_presentation` | YOLO26s-seg masks matched one-to-one to tracks. |
| `03-roles-teams` | `role_team_cli` | Generic CLIP role hypotheses and masked torso-color groups. Team A/B are anonymous clip-local groups. Unresolved rows stay unknown. |
| `04-sam3-ball` | `sam3_ball_cli` | SAM 3 basketball detection and native video tracking. Keep image-space observations and predictions distinguishable. |
| `05-ball-poses` | `pose_cache_cli` | YOLO26n-pose evidence near the ball for conservative wrist/body association. |
| `sam3-hoop-boxes-stride-*` | `sam3_hoop_cli` | Sampled hoop/backboard boxes with extra frames near likely ball approaches. Default stride is 5. Use stride 1 for the full-rate reference. |
| `06-final-shots-boxes-stride-*` | `ball_fusion_cli` | Combines roles, ball, poses and hardware. Exports control estimates, pass events and shot candidates. Optional backboard calibration refines supported floor geometry. |
| `07-jerseys` | `jersey_cli` | RapidOCR torso crops, per-frame enriched labels and traceable segment evidence. Sustained uniform changes and frame-edge gaps can split segments. Bounded follow-up sampling checks plausible reads. |
| `08-scene-review` | `scene_review_cli` | Offline HTML and synchronized broadcast MP4, 3D court/camera view, display layers, event jumps and supporting jersey crops. |

Track IDs are run-local association labels. Appearance ReID links observations
with uncertainty. A jersey assignment is clip-local evidence for a number and
can be wrong even when several crops agree. The latest OCR change accepts an
isolated silhouette-supported uppercase `S` as a fallback candidate for `5`
when no accepted numeric line exists, recording the original OCR text.
Segment-level confirmation still governs assignment. The scene review shows
assigned numbers on broadcast boxes when available and jumps to the estimated
release for shot candidates when present, with contact as the fallback.

Court homographies map points on the floor. A player's estimated footpoint
stands in for floor contact. Camera pans and zooms can change the mapping, and
offline smoothing and bounded review interpolation use future frames. A ball
in flight has image-space evidence. Any court arc is a visualization of an
inferred event and a nominal basket position. Basket-box proximity is only a
shot candidate, and a recent measured controller is only an inferred shooter.
Short ball-track interruptions can be bridged in shot attribution within the
configured limits. Preserve unknown values and camera-cut boundaries.

## Running and inspecting work

Develop in VS Code with local CPU tests, geometry and cached-data replays.
The Windows workstation lacks an NVIDIA GPU. Use the Colab VS Code extension
for interactive notebook work, or the Google Colab CLI in WSL for scripted
runs and automated retrieval. Local Python edits require explicit staging.
[README Colab setup](../README.md#colab-cli-from-windows) covers installation,
Google ADC, Drive staging, and gated SAM 3 access.

```powershell
# From the repo root with the project Python environment active
python -m pytest -q tests
python -m pytest -q tests -m requires_torch

# Check source archive and generated driver locally
pwsh -NoProfile -File ./scripts/run_colab.ps1 -Auth adc -Clip attack_clip2 -PrepareOnly

# Execute a fresh short-clip run when assets and credentials are staged
pwsh -NoProfile -File ./scripts/run_colab.ps1 -Auth adc -Clip attack_clip2
```

Scope pytest to `tests/` so downloaded model repositories under `models/`
are excluded. The default excludes the PyTorch-marked test. Run it separately
on a working Torch runtime. The Windows runner packages and verifies source,
records the input hash and settings, streams logs and tries to retrieve the
validated result bundle under `outputs/colab-cli/<run-id>/`. Intermediate
artifacts persist in Drive. Sign-in or Drive consent can require user action.
The runner attempts to release GPU sessions on exit. If a session is left
active, check with `wsl.exe --exec bash -lc 'colab --auth adc sessions'` and stop
the specific run with `colab --auth adc stop -s <run-id>` in WSL.

Use a completed automatic fusion directory and its original video to replay
only the OCR and review stages. Set `$fusion` and `$video` to the matching paths
and choose fresh output directories.

```powershell
python -m tacticalai.jersey_cli --source $fusion --video $video --output outputs/jersey-check
python -m tacticalai.scene_review_cli --run $fusion --video $video --jersey-run outputs/jersey-check --output outputs/scene-check --title 'Scene check'
```

Use `--recompute-shots` on the review exporter to exercise current shot
inference over compatible cached frame data. Read `--help` and exact run
metadata before reproducing an older command. For everyday review, open the
annotated MP4 in VLC and keep findings in chat. Use the existing scene review
when its synchronized layers or clickable evidence are needed. Deliver
automatic outputs with model hypotheses and interpolation labeled. Manual
spot checks are for evaluation and tuning evidence.

## Saved evidence and reproducibility

| Evidence | Use and limits |
| --- | --- |
| Local `outputs/colab-cli/cli-4652d2cf32cf/direct-results/` | December `attack_clip` T4 run, with the saved source/video hashes, 150 frames, stride 5 and holder age 1.25 s. Summary records 124 detected ball states, 7 predicted, 19 absent, two pass events, one shot-contact candidate and zero attributed shots. These are pipeline counts. The logs also record a connection loss and a retry directory collision, so this does not establish reliable unattended retrieval. |
| Local `outputs/attack-clip-jersey-s-as-five/` | Completed automatic OCR development output with 294 sampled crops, 23 segments and two assigned jersey IDs. The scene export was exercised locally against its matching fusion frames. The counts do not measure correct reads, identity accuracy or improvement. |
| Local `outputs/colab-cli/cli-5b071cfde6a2/results/` | Beer Sheva clip 11 L4 run with backboard calibration enabled. Its manifest also records pass-through suppression, a setting from separate development work. Use it only with that exact configuration and provenance. |
| `main` handoff, `outputs/colab-cli/beer-sheva-3-1128/` | Older clip 10 fusion snapshot with annotated replay, frame/event exports and logs. Useful for inspecting historical outputs. |

Artifacts under `outputs/` are usually workstation-local. A folder name,
rendered overlay or archive alone does not establish a completed experiment.
Check stage completion, source/video/model hashes, exact settings, runtime
versions, logs and the expected frame timeline. Notebook cache reuse checks
stage fingerprints based on run inputs/configuration, the stage command and
upstream fingerprints. Preserve the original comparison inputs before changes.

Use [compare_runs.py](../scripts/compare_runs.py) for same-video before/after
diagnostics. Pass `--before-stage` and `--after-stage` when a run root contains
multiple candidate stages. It checks source-video hashes, frame counts,
frame indices, FPS, timestamps and finite inputs. For tracker comparisons,
hold weights, detector settings and video constant and report resolved ReID
and GMC. Use a shared detection cache for association-only comparisons.
Separate processing time from playback FPS. Use independent annotations
to measure detection recall/precision, identity switches, floor projection,
and event attribution. Camera roughness and visualization quality alone do
not establish calibration accuracy.

## Historical experiment references

- **Tracking and identity.** [Two-clip baseline](BASELINE_RESULTS_20261015.md),
  [occlusion results](OCCLUSION_RESULTS_20261015.md),
  [restored identity baseline](RESTORED_IDENTITY_BASELINE.md), and
  [ReID regression](REID_REGRESSION_20261021.md). The earlier TrackTrack + ReID
  presentation had a confirmed clip-1 switch from player ID 87 to a sideline
  person labeled ID 96. Treat it as a regression case.
- **Geometry.** [Homography](HOMOGRAPHY.md),
  [KaliCalib checkpoint comparison](KALICALIB_REFERENCE_20261018.md),
  [offline projection smoothing](PROJECTION_SMOOTHING.md), and
  [backboard refinement](BACKBOARD_CALIBRATION.md). The earlier two-clip
  smoothing presentation was visually accepted. Its reduced roughness was a
  diagnostic, and some historical displays used manually reviewed roles.
- **People layers.** [Automatic roles and teams](ROLES_TEAMS_20261021.md),
  [unlinked detections](UNLINKED_PEOPLE_20261021.md), and
  [floor-context display](TEAM_COLORS_FLOOR_20261021.md).
- **Ball and review.** [Standalone ball experiments](BALL_TRACKING.md),
  [local ball/player fusion](LOCAL_BALL_FUSION.md),
  [rim probes](RIM_DETECTION.md) and [3D minimap](MINIMAP_3D_DEMO.md).
  Crowd false positives and low ball recall in older runs remain useful
  failure examples. Filled control intervals are estimates.
- **Evaluation and ownership.** [Evaluation checklist](EVALUATION.md),
  [research backlog](PROJECT_TASKS.md), and [Git checkpoints](GIT_WORKFLOW.md).
  Reconcile older next steps with this handoff and the active branch. The
  original longer handoff remains in Git history.
