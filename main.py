import argparse
import time

import cv2

from trainer.config import CAMERA_INDEX, EXERCISE_SPECS, WINDOW_TITLE
from trainer.exercises import ExerciseCounter, extract_measurement
from trainer.pose import PoseTracker
from trainer.ui import GymUI


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Personal Trainer with MediaPipe Pose")
    parser.add_argument(
        "--exercise",
        choices=tuple(EXERCISE_SPECS.keys()),
        default="curls",
        help="Starting exercise mode",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=CAMERA_INDEX,
        help="Webcam index (default: 0)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to pose_landmarker_lite.task (used only for MediaPipe Tasks backend)",
    )
    return parser.parse_args()


def _draw_angle_near_joint(frame, angle, anchor_norm):
    if angle is None or anchor_norm is None:
        return
    h, w = frame.shape[:2]
    x = int(anchor_norm[0] * w)
    y = int(anchor_norm[1] * h)
    cv2.putText(
        frame,
        str(int(angle)),
        (x + 10, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    args = parse_args()
    current_key = args.exercise

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {args.camera}")

    pose_tracker = PoseTracker(model_path=args.model)
    counter = ExerciseCounter(current_key)
    ui = GymUI()

    prev_time = time.perf_counter()
    fps = 0.0

    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            results = pose_tracker.process(frame)
            pose_tracker.draw_skeleton(frame, results)

            measurement = extract_measurement(results, current_key)
            output = counter.update(measurement)
            _draw_angle_near_joint(frame, output.angle, measurement.anchor)

            now = time.perf_counter()
            dt = max(now - prev_time, 1e-6)
            fps = 1.0 / dt
            prev_time = now

            accent = counter.spec.accent_bgr
            ui.draw(frame, output, accent, fps)
            cv2.imshow(WINDOW_TITLE, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("1"):
                current_key = "curls"
                counter.switch_exercise(current_key)
            if key == ord("2"):
                current_key = "squats"
                counter.switch_exercise(current_key)
            if key == ord("r"):
                counter.reset()
    finally:
        cap.release()
        pose_tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
