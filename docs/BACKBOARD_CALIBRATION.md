# Backboard-assisted court calibration

The Beer Sheva cache contains SAM3 backboard boxes. The pilot uses each box
to locate the board in the source image, then fits its four painted outer
edges and intersects them to recover perspective corners. It matches the board
to one of two nominal court ends using the saved camera. The 3D fit uses the
board corners and sample floor projections from the saved KaliCalib estimate.
Rotation, translation, focal length, and principal point can adjust under
constraints. The resulting camera projects the plane at ground height.

Between camera keyframes, the pilot tracks floor features using forward and
backward optical flow and a robust image-to-image homography. It masks tracked
people and broadcast graphics. During the pan between baskets, floor tracking
combines neighboring KaliCalib estimates. Each contribution is bounded to
0.33 seconds and stays within its camera shot. Future frames contribute in
this offline pass. Missing evidence breaks the motion chain. The pilot keeps
the source tracker IDs and uses the original bounding box foot approximation
for each new projection.

## Reproduce

```powershell
python -m tacticalai.backboard_calibration_cli --source outputs/beer-sheva-10-handler-passes-v2 --video "data/Offense vs Beer Sheva/10.mp4" --output outputs/backboard-calibration-pilot-v2 --checks outputs/court-calibration-audit/beer-sheva-hybrid-checks.json
python -m tacticalai.minimap_3d_cli --run outputs/backboard-calibration-pilot-v2 --video "data/Offense vs Beer Sheva/10.mp4" --output outputs/court-vision-demo-v3/beer-sheva-backboard --title "Beer Sheva | Calibration pilot"
```

`--checks` is optional. The file supplies held-out draft landmark clicks
for evaluation only. `--export-variant floor_flow` exports the floor-only
comparison using the same temporal tracking. Each run writes both variants
to `camera.jsonl`, including corner observations, rejection reasons, and
temporal support. The run manifest records the calibration metrics and
verified source hashes.

## Enable in the main flow

Pass `-BackboardCalibration` to `scripts/run_colab.ps1`, or set
`BACKBOARD_CALIBRATION = True` in the full Colab notebook. For a local fusion
run, pass `--backboard-calibration` to `tacticalai.ball_fusion_cli`.
The stage runs after loading SAM3 hardware observations and before fusion
uses projected floor positions. The run exports `backboard_calibration.json`
with per-frame evidence. Camera-only or missing board observations can use
floor motion. Shot-side attribution continues to use the upstream camera
pose. The option is off by default.

## Beer Sheva pilot

| Method | Median error on five draft floor landmarks | p90 floor movement between frames | Largest floor movement between frames |
| --- | ---: | ---: | ---: |
| Saved KaliCalib and flow | 0.40 m | 0.15 m | 1.01 m |
| Floor and revised flow | 0.33 m | 0.019 m | 0.058 m |
| Floor, backboard and revised flow | 0.29 m | 0.019 m | 0.058 m |

The temporal metric uses the same floor feature tracks as the propagation and
measures consistency. The five landmark clicks check absolute floor alignment
on three frames. They give a preliminary accuracy comparison. The board
passed geometry gates on 30 camera keyframes. The camera and court dimensions
remain nominal, and this calibration trial covers one broadcast clip.
