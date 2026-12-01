# capWM

A small world model learned from phone videos of a finger pushing a bottle cap, used by a sampling planner to drive a simulated Franka Panda that pushes the cap to a goal around obstacles (MuJoCo).

It supports world models being more sample-efficient than VLAs: on the same 9 minutes of clips, the world-model planner succeeds in about two-thirds of episodes, while a fine-tuned SmolVLA succeeds in none.

<img src="docs/animations/opposite_world_panda.gif" width="300"/>

More example episodes are in [docs/animations/](docs/animations/).

## Overview

1. **Tracking**: fingertip (MediaPipe) and cap (colour) are tracked in overhead phone clips and mapped to metres, sampled at 10 Hz.
2. **World model**: an ensemble of five small MLPs predicts the cap's displacement from its position relative to the fingertip and the fingertip's displacement. Ensemble disagreement serves as uncertainty.
3. **Planner**: cross-entropy method over 12-step probe paths (1024 samples, 4 rounds), cost = geodesic distance to goal + collision penalties + uncertainty + effort.
4. **Simulation**: a Panda holding a 7.5 mm probe pushes the cap in MuJoCo. The probe size matches the contact distance seen in the clips.

## Quickstart

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[test]"
git lfs pull   # model checkpoint, meshes, animations

# run the world-model planner with the shipped checkpoint (headless: MUJOCO_GL=egl)
python scripts/plan.py --model models/wm_video_h0.pt \
    --opposite --episodes 10 --seed 600 --out outputs/eval/demo.json
```

## Data

Phone fixed above a 28 × 37 cm board. A 3 cm bottle cap is pushed with the index finger among 1.5 cm obstacles. 68 clips (9 min): straight pushes, multi-direction sequences around obstacles, fast and slow pushes, and 14 clips where the finger moves near the cap without touching it. 1080p, 30 fps, AE/AF locked. Tracking yields 3367 transitions (fingertip position, cap position, fingertip move, cap move). Split: 48 train / 10 val / 10 test clips.

<img src="docs/animations/tracking.gif" width="200"/>

Download the clips (543 MB):

```bash
curl -L -o phone_clips.zip \
    https://github.com/arthurlevis/capWM/releases/download/data-v1/phone_clips.zip
unzip -q phone_clips.zip -d data/raw
```

## Training & evaluation

```bash
# 1. calibrate the board & extract 10 Hz trajectories from data/raw/
python scripts/calibrate_all.py
python scripts/extract_videos.py --overlay

# 2. train the world model
python scripts/train_state_wm.py --data data/processed/video --out models/wm_video_h0.pt

# 3. run the planner on a layout (--opposite or --barrier)
python scripts/plan.py --model models/wm_video_h0.pt --opposite --episodes 100 --seed 600 \
    --out outputs/eval/eval_opposite.json --save-logs outputs/logs/logs_opposite.npy

# 4. render episodes
# top-down schematic for every logged episode (fast, reads the logs)
python scripts/render_all_episodes.py --logs outputs/logs/logs_opposite.npy --out docs/media/opposite
# MuJoCo view of the Panda for chosen episodes (slow, replays them in the simulator)
python scripts/render_panda_episodes.py --layout opposite --episodes 1 2 3 --out docs/media/opposite/panda
```

See [scripts/README.md](scripts/README.md) for every script and what it writes.

## Training on your own data

The pipeline assumes the same kind of setup as the provided clips:

- **Camera**: phone fixed overhead, the whole board in view, exposure and focus locked. Any frame rate works because tracks are resampled to 10 Hz.
- **Board**: a rectangular box with a dark rim, which `calibrate_all.py` detects to map pixels to metres.
- **Object**: a blue disc, tracked by colour (`blue_cylinder_tracker` in [src/pushwm/vision/track.py](src/pushwm/vision/track.py)). For a different colour, change its HSV range.
- **Pusher**: a bare index finger, tracked by MediaPipe hand landmarks.

Then:

1. Put the measured board, object and obstacle sizes in [configs/default.yaml](configs/default.yaml) (`box`, `cylinder`, `obstacles`). These are used both for calibration and for building the simulated scene.
2. Put your clips (`.mov`, `.mp4`, …) in `data/raw/`, or pass `--videos <dir>` to the first two scripts.
3. Run steps 1–3 above. Check the calibration with `data/calib/per_clip_sheet.jpg` and the tracking with the overlay videos in `data/processed/video/overlays/`.

Include pushes from many directions and some clips where the finger moves near the object without touching it, so the model learns when contact starts.

## Project structure

```
src/pushwm/     vision (calibration, tracking), data, models, planning, sim
scripts/        one script per pipeline step
models/         trained checkpoint (Git LFS)
assets/         Franka Panda MJCF and MediaPipe hand model (Git LFS)
configs/        default parameters
data/calib/     board calibration
docs/           example animations
tests/          pytest suite
```

## Tests

```bash
pytest tests
```

Two tests use a recorded clip and are skipped, with a message, until the clips are downloaded to `data/raw/`.

## Acknowledgements

- Franka Emika Panda model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0, see [assets/franka_emika_panda/LICENSE](assets/franka_emika_panda/LICENSE)).
- Hand landmark model from [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache-2.0).
- Simulation with [MuJoCo](https://github.com/google-deepmind/mujoco).

## License

MIT, see [LICENSE](LICENSE).
