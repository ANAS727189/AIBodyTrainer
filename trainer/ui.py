from typing import Any

import cv2

from .config import THEME
from .exercises import ExerciseOutput


class GymUI:
    def _blend_rect(
        self,
        frame: Any,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color: tuple[int, int, int],
        alpha: float = 0.7,
    ) -> None:
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    def _draw_progress_bar(
        self, frame: Any, x: int, y: int, w: int, h: int, progress: float, accent: tuple[int, int, int]
    ) -> None:
        cv2.rectangle(frame, (x, y), (x + w, y + h), THEME["panel_soft"], -1)
        fill_w = int(w * max(0.0, min(1.0, progress)))
        if fill_w > 0:
            cv2.rectangle(frame, (x, y), (x + fill_w, y + h), accent, -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 0), 1)

    def draw(
        self,
        frame: Any,
        output: ExerciseOutput,
        accent: tuple[int, int, int],
        fps: float,
    ) -> None:
        h, w = frame.shape[:2]

        self._blend_rect(frame, 0, 0, w, 92, THEME["bg_dark"], alpha=0.78)
        cv2.rectangle(frame, (0, 88), (w, 92), accent, -1)
        cv2.putText(
            frame,
            "AI BODY TRAINER",
            (22, 36),
            cv2.FONT_HERSHEY_DUPLEX,
            0.95,
            THEME["text_primary"],
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Gym Mode",
            (25, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            THEME["text_muted"],
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"FPS {fps:0.1f}",
            (w - 140, 64),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            THEME["text_primary"],
            2,
            cv2.LINE_AA,
        )

        panel_x2 = min(380, w - 10)
        self._blend_rect(frame, 18, 112, panel_x2, h - 20, THEME["panel"], alpha=0.72)

        cv2.putText(
            frame,
            output.exercise_label,
            (34, 152),
            cv2.FONT_HERSHEY_DUPLEX,
            0.72,
            THEME["text_primary"],
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "REPS",
            (34, 194),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            THEME["text_muted"],
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            str(output.reps),
            (34, 275),
            cv2.FONT_HERSHEY_DUPLEX,
            2.4,
            accent,
            3,
            cv2.LINE_AA,
        )

        cv2.putText(
            frame,
            f"STAGE: {output.stage}",
            (34, 318),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            THEME["text_primary"],
            2,
            cv2.LINE_AA,
        )

        angle_text = "--" if output.angle is None else f"{int(output.angle)} deg"
        cv2.putText(
            frame,
            f"ANGLE: {angle_text}",
            (34, 352),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            THEME["text_primary"],
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"SIDE: {output.side}",
            (34, 386),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            THEME["text_primary"],
            2,
            cv2.LINE_AA,
        )

        self._draw_progress_bar(frame, 34, 418, panel_x2 - 58, 24, output.progress, accent)
        cv2.putText(
            frame,
            f"FORM CUE: {output.cue}",
            (34, 465),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            accent if output.tracking_ok else THEME["warning"],
            2,
            cv2.LINE_AA,
        )

        if not output.tracking_ok:
            cv2.putText(
                frame,
                "Tracking lost: Keep full body visible",
                (34, 500),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                THEME["warning"],
                2,
                cv2.LINE_AA,
            )

        footer_text = "Controls: [1] Curls  [2] Squats  [R] Reset  [Q] Quit"
        cv2.putText(
            frame,
            footer_text,
            (24, h - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            THEME["text_primary"],
            2,
            cv2.LINE_AA,
        )

