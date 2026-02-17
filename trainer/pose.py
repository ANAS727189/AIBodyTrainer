from pathlib import Path
from typing import Any, Optional
import time
import urllib.request

import cv2
import mediapipe as mp

from .config import MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE

if hasattr(mp, "solutions"):
    PoseLandmark = mp.solutions.pose.PoseLandmark
else:
    from mediapipe.tasks.python.vision import pose_landmarker as pose_landmarker_module

    PoseLandmark = pose_landmarker_module.PoseLandmark


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


def get_primary_landmarks(results: Any) -> Optional[list[Any]]:
    if results is None:
        return None
    if hasattr(mp, "solutions"):
        if not getattr(results, "pose_landmarks", None):
            return None
        return results.pose_landmarks.landmark

    poses = getattr(results, "pose_landmarks", None)
    if not poses:
        return None
    return poses[0]


class PoseTracker:
    def __init__(self, model_path: Optional[str] = None) -> None:
        self._backend = "solutions" if hasattr(mp, "solutions") else "tasks"
        self._last_timestamp_ms = 0

        if self._backend == "solutions":
            self._mp_pose = mp.solutions.pose
            self._mp_drawing = mp.solutions.drawing_utils
            self._pose = self._mp_pose.Pose(
                min_detection_confidence=MIN_DETECTION_CONFIDENCE,
                min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
            )
            self._landmark_style = self._mp_drawing.DrawingSpec(
                color=(80, 80, 80), thickness=2, circle_radius=2
            )
            self._connection_style = self._mp_drawing.DrawingSpec(
                color=(0, 180, 255), thickness=2, circle_radius=2
            )
            return

        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision import pose_landmarker as pose_landmarker_module
        from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

        self._task_pose = pose_landmarker_module
        model_asset = self._resolve_model_path(model_path)
        options = pose_landmarker_module.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_asset)),
            running_mode=VisionTaskRunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_pose_presence_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
            output_segmentation_masks=False,
        )
        self._pose = pose_landmarker_module.PoseLandmarker.create_from_options(options)

    def _resolve_model_path(self, model_path: Optional[str]) -> Path:
        if model_path:
            target = Path(model_path).expanduser().resolve()
        else:
            target = Path(__file__).resolve().parents[1] / "models" / "pose_landmarker_lite.task"

        if target.exists():
            return target

        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(MODEL_URL, str(target))
        except Exception as exc:
            raise RuntimeError(
                "MediaPipe Tasks backend needs a pose model file.\n"
                f"Download failed from {MODEL_URL}\n"
                f"Place the model at: {target}\n"
                f"or run with --model /path/to/pose_landmarker_lite.task\n"
                f"Original error: {exc}"
            ) from exc
        return target

    def process(self, frame_bgr: Any) -> Any:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self._backend == "solutions":
            rgb.flags.writeable = False
            results = self._pose.process(rgb)
            rgb.flags.writeable = True
            return results

        timestamp_ms = int(time.monotonic() * 1000.0)
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return self._pose.detect_for_video(mp_image, timestamp_ms)

    def draw_skeleton(self, frame_bgr: Any, results: Any) -> None:
        landmarks = get_primary_landmarks(results)
        if not landmarks:
            return

        if self._backend == "solutions":
            self._mp_drawing.draw_landmarks(
                frame_bgr,
                results.pose_landmarks,
                self._mp_pose.POSE_CONNECTIONS,
                self._landmark_style,
                self._connection_style,
            )
            return

        h, w = frame_bgr.shape[:2]
        for edge in self._task_pose.PoseLandmarksConnections.POSE_LANDMARKS:
            start = landmarks[edge.start]
            end = landmarks[edge.end]
            p1 = (int(start.x * w), int(start.y * h))
            p2 = (int(end.x * w), int(end.y * h))
            cv2.line(frame_bgr, p1, p2, (0, 180, 255), 2, cv2.LINE_AA)

        for lm in landmarks:
            center = (int(lm.x * w), int(lm.y * h))
            cv2.circle(frame_bgr, center, 3, (90, 90, 90), -1, cv2.LINE_AA)

    def close(self) -> None:
        self._pose.close()
