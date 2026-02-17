from dataclasses import dataclass
from typing import Dict, Tuple


WINDOW_TITLE = "AI Personal Trainer"
CAMERA_INDEX = 0

MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.6
MIN_LANDMARK_VISIBILITY = 0.55


@dataclass(frozen=True)
class ExerciseSpec:
    key: str
    label: str
    joint_label: str
    up_threshold: float
    down_threshold: float
    accent_bgr: Tuple[int, int, int]
    cue_up: str
    cue_down: str


EXERCISE_SPECS: Dict[str, ExerciseSpec] = {
    "curls": ExerciseSpec(
        key="curls",
        label="Bicep Curls",
        joint_label="Elbow Angle",
        up_threshold=40.0,
        down_threshold=160.0,
        accent_bgr=(0, 140, 255),
        cue_up="Curl Up",
        cue_down="Lower Slow",
    ),
    "squats": ExerciseSpec(
        key="squats",
        label="Squats",
        joint_label="Knee Angle",
        up_threshold=165.0,
        down_threshold=95.0,
        accent_bgr=(46, 204, 113),
        cue_up="Drive Up",
        cue_down="Sit Back",
    ),
}


THEME = {
    "bg_dark": (18, 18, 18),
    "panel": (30, 30, 30),
    "panel_soft": (42, 42, 42),
    "text_primary": (242, 242, 242),
    "text_muted": (170, 170, 170),
    "warning": (0, 102, 255),
}

