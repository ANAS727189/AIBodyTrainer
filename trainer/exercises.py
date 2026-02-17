from dataclasses import dataclass
from typing import Any, Optional, Tuple

from .config import EXERCISE_SPECS, ExerciseSpec, MIN_LANDMARK_VISIBILITY
from .geometry import calculate_angle, clamp, ema
from .pose import PoseLandmark, get_primary_landmarks


@dataclass
class PoseMeasurement:
    angle: Optional[float]
    side: str
    tracking_ok: bool
    anchor: Optional[Tuple[float, float]]


@dataclass
class ExerciseOutput:
    exercise_label: str
    reps: int
    stage: str
    angle: Optional[float]
    progress: float
    cue: str
    side: str
    tracking_ok: bool


def _landmark_xyv(landmarks: Any, pose_landmark: Any) -> Tuple[float, float, float]:
    point = landmarks[int(pose_landmark)]
    visibility = float(getattr(point, "visibility", 1.0))
    presence = float(getattr(point, "presence", 1.0))
    return point.x, point.y, min(visibility, presence)


def _triplet_angle(
    landmarks: Any, a: Any, b: Any, c: Any
) -> Tuple[Optional[float], float, Optional[Tuple[float, float]]]:
    ax, ay, av = _landmark_xyv(landmarks, a)
    bx, by, bv = _landmark_xyv(landmarks, b)
    cx, cy, cv = _landmark_xyv(landmarks, c)
    visibility = min(av, bv, cv)
    if visibility < MIN_LANDMARK_VISIBILITY:
        return None, visibility, None
    angle = calculate_angle((ax, ay), (bx, by), (cx, cy))
    return angle, visibility, (bx, by)


def extract_measurement(results: Any, exercise_key: str) -> PoseMeasurement:
    landmarks = get_primary_landmarks(results)
    if not landmarks:
        return PoseMeasurement(None, "N/A", False, None)

    if exercise_key == "curls":
        left_angle, left_vis, left_anchor = _triplet_angle(
            landmarks,
            PoseLandmark.LEFT_SHOULDER,
            PoseLandmark.LEFT_ELBOW,
            PoseLandmark.LEFT_WRIST,
        )
        right_angle, right_vis, right_anchor = _triplet_angle(
            landmarks,
            PoseLandmark.RIGHT_SHOULDER,
            PoseLandmark.RIGHT_ELBOW,
            PoseLandmark.RIGHT_WRIST,
        )

        if left_angle is None and right_angle is None:
            return PoseMeasurement(None, "N/A", False, None)
        if right_angle is None or (left_angle is not None and left_vis >= right_vis):
            return PoseMeasurement(left_angle, "LEFT", True, left_anchor)
        return PoseMeasurement(right_angle, "RIGHT", True, right_anchor)

    left_angle, left_vis, left_anchor = _triplet_angle(
        landmarks,
        PoseLandmark.LEFT_HIP,
        PoseLandmark.LEFT_KNEE,
        PoseLandmark.LEFT_ANKLE,
    )
    right_angle, right_vis, right_anchor = _triplet_angle(
        landmarks,
        PoseLandmark.RIGHT_HIP,
        PoseLandmark.RIGHT_KNEE,
        PoseLandmark.RIGHT_ANKLE,
    )

    valid_angles = [a for a in (left_angle, right_angle) if a is not None]
    if not valid_angles:
        return PoseMeasurement(None, "N/A", False, None)

    mean_angle = sum(valid_angles) / len(valid_angles)
    if left_anchor and right_anchor:
        anchor = ((left_anchor[0] + right_anchor[0]) * 0.5, (left_anchor[1] + right_anchor[1]) * 0.5)
        side = "BOTH"
    elif left_anchor:
        anchor = left_anchor
        side = "LEFT"
    else:
        anchor = right_anchor
        side = "RIGHT"
    _ = left_vis, right_vis  # Keep for potential future confidence diagnostics.
    return PoseMeasurement(mean_angle, side, True, anchor)


class ExerciseCounter:
    def __init__(self, exercise_key: str = "curls") -> None:
        self.spec: ExerciseSpec = EXERCISE_SPECS[exercise_key]
        self.reps = 0
        self.stage = "READY"
        self._smoothed_angle: Optional[float] = None

    def switch_exercise(self, exercise_key: str) -> None:
        self.spec = EXERCISE_SPECS[exercise_key]
        self.reset()

    def reset(self) -> None:
        self.reps = 0
        self.stage = "READY"
        self._smoothed_angle = None

    def update(self, measurement: PoseMeasurement) -> ExerciseOutput:
        if not measurement.tracking_ok or measurement.angle is None:
            return ExerciseOutput(
                exercise_label=self.spec.label,
                reps=self.reps,
                stage=self.stage,
                angle=self._smoothed_angle,
                progress=0.0,
                cue="Step into frame",
                side=measurement.side,
                tracking_ok=False,
            )

        self._smoothed_angle = ema(measurement.angle, self._smoothed_angle, alpha=0.35)
        angle = self._smoothed_angle

        if self.spec.key == "curls":
            if angle > self.spec.down_threshold:
                self.stage = "DOWN"
            if angle < self.spec.up_threshold and self.stage == "DOWN":
                self.stage = "UP"
                self.reps += 1
            progress = clamp(
                (self.spec.down_threshold - angle)
                / (self.spec.down_threshold - self.spec.up_threshold)
            )
        else:
            if angle < self.spec.down_threshold:
                self.stage = "DOWN"
            if angle > self.spec.up_threshold and self.stage == "DOWN":
                self.stage = "UP"
                self.reps += 1
            progress = clamp(
                (self.spec.up_threshold - angle)
                / (self.spec.up_threshold - self.spec.down_threshold)
            )

        cue = self.spec.cue_up if self.stage == "DOWN" else self.spec.cue_down
        return ExerciseOutput(
            exercise_label=self.spec.label,
            reps=self.reps,
            stage=self.stage,
            angle=angle,
            progress=progress,
            cue=cue,
            side=measurement.side,
            tracking_ok=True,
        )
