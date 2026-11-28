# Court vision

The reference recording shows a synchronized broadcast pane and a court pane
that moves from a tilted view to overhead. The court lines, elevated baskets,
and track markers change perspective together. A separate highlight marks the
apparent ball handler. A scene with one floor coordinate system and a movable
virtual camera reproduces that behavior. The recording doesn't establish which
renderer it uses or how it estimates player positions.

TacticalAI renders an original hardwood court on a raised platform. Each
automatic track that has an eligible floor position drives a marker on the
court and a corresponding foot ring in the broadcast. Short trails stop at
missing observations, shot changes, or large position jumps. Group colors are
clip-local estimates, and marker labels are tracker IDs. The gold halo uses the
cached handler estimate when the corresponding track is visible. Marker height
and hoop geometry are illustrative. The replay contains no measured 3D ball
trajectory.

The overhead camera matches the 2D minimap convention: court X runs right
and court Y runs down toward the near sideline on these two broadcasts.

## Reproduce locally

The renderer takes a completed automatic run and the original, matching video.
It checks source hashes and timestamps, renders on CPU, and decodes the exported
MP4 end to end. No GPU or new model inference is required. The optional
`preview` install includes the FFmpeg binary.

```powershell
python -m pip install -e ".[preview]"
python -m tacticalai.minimap_3d_cli --run outputs/beer-sheva-10-handler-passes-v2 --video "data/Offense vs Beer Sheva/10.mp4" --output outputs/court-vision-demo-v2/beer-sheva --title "Beer Sheva"
python -m tacticalai.minimap_3d_cli --run outputs/galil-30s-minimap-passes-v3 --video data/raw/galil_elion_offense_30s.mp4 --output outputs/court-vision-demo-v2/galil --title "Galil Elyon" --start 2 --end 10
```

Each new output directory contains `replay.mp4`, `poster.jpg`, and
`render.json`. The manifest records the source frames, hashes, rendered range,
and decoded frame count. The upstream exports retain the per-frame evidence.
The Galil cut was selected from a continuous broadcast sequence with usable
court projections. Neither replay measures tracking or calibration accuracy.
