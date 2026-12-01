# scripts

One command per step, in pipeline order. All paths are relative to the repo root; set `MUJOCO_GL=egl` for headless rendering.

| step | script | writes |
|---|---|---|
| calibrate the board once per session | `calibrate_all.py` | `data/calib/` |
| videos → 10 Hz trajectories | `extract_videos.py` | `data/processed/video/`, `data/processed/tracks/` |
| train the world model | `train_state_wm.py` | a checkpoint (`models/`) |
| run the planner on a layout | `plan.py --opposite\|--barrier` | `outputs/eval/`, `outputs/logs/` |
| render episodes | `render_all_episodes.py` (schematic gif per episode, uses `render_schematic.py`), `render_panda_episodes.py` (isometric robot view) | `docs/media/` |
