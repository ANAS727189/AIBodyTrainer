# AI Personal Trainer (Pose Estimation)

A modular webcam-based fitness tracker using MediaPipe Pose.

It tracks body joints and counts reps for:
- Bicep Curls
- Squats


## Project Structure

```text
AIBodyTrainer/
  main.py
  requirements.txt
  trainer/
    config.py
    geometry.py
    pose.py
    exercises.py
    ui.py
```

## Setup

```bash
cd AIBodyTrainer
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

Optional:

```bash
python main.py --exercise squats --camera 0
```

If your environment uses MediaPipe Tasks backend (common on Python 3.12), first run may auto-download a pose model file.
You can also pass it explicitly:

```bash
python main.py --model models/pose_landmarker_lite.task
```

## Controls

- `1`: switch to bicep curls
- `2`: switch to squats
- `R`: reset rep counter
- `Q` or `Esc`: quit

## Notes

- Keep your full body visible for stable tracking.
- Curls use the best visible arm (left or right).
- Squats use average knee angle from available sides.
- Python 3.12 can expose a Tasks-only MediaPipe API (no `mp.solutions`). This project now supports both APIs.
