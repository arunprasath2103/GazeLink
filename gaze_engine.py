"""
gaze_engine.py  (v4 — proportional wink speed)
────────────────────────────────────────────────────
• Uses mediapipe.tasks FaceLandmarker (works on mediapipe >= 0.10)
• Auto-downloads face_landmarker.task model on first run (~25 MB)
• gaze_x is negated so LEFT gaze → negative X  (fixes mirror swap)

Vertical (Y) control — single-eye winks:
  Wink RIGHT eye only  →  UP   (speed ∝ how far eye closes)
  Wink LEFT  eye only  →  DOWN (speed ∝ how far eye closes)
  Both open / both closed → no vertical movement

Vertical speed is now proportional to EAR drop, matching the
continuous iris-ratio signal used for horizontal — so left/right
and up/down move at the same speed at equivalent deflection.
Both-eyes blink is still detected and used for click.
"""

import os
import urllib.request
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe import Image as MpImage, ImageFormat

# ─── Model auto-download ───────────────────────────────────────────────────────
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")


def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("[Gazelink] Downloading face landmarker model (~25 MB)…")
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("[Gazelink] Model downloaded ✓")
        except Exception as e:
            raise RuntimeError(
                f"Could not download MediaPipe model: {e}\n"
                f"Download manually:\n  {MODEL_URL}\nSave as: {MODEL_PATH}"
            )


# ─── Landmark indices ──────────────────────────────────────────────────────────
LEFT_EYE_OUTER  = 33;  LEFT_EYE_INNER  = 133
LEFT_EYE_TOP    = 159; LEFT_EYE_BOTTOM = 145
RIGHT_EYE_OUTER = 362; RIGHT_EYE_INNER = 263
RIGHT_EYE_TOP   = 386; RIGHT_EYE_BOTTOM= 374
LEFT_IRIS  = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]
BLINK_THRESHOLD = 0.20


@dataclass
class GazeData:
    gaze_x:     float   # -1 = LEFT screen edge … +1 = RIGHT screen edge
    gaze_y:     float   # -1 = TOP  screen edge … +1 = BOTTOM screen edge
    direction:  str     # "LEFT", "UP-RIGHT", "CENTER", …
    left_iris:  Tuple
    right_iris: Tuple
    blink_left: bool
    blink_right:bool


class GazeTracker:
    """
    Iris-based gaze tracker using the MediaPipe Tasks FaceLandmarker.

    KEY FIX: The webcam frame is mirrored (cv2.flip) for display so the
    image feels like a mirror, but MediaPipe landmark X coordinates are
    in the ORIGINAL (un-flipped) space.  That causes gaze_x to report
    the opposite direction.  We fix this by negating raw_x so that
    looking LEFT gives a negative gaze_x and looking RIGHT gives positive.
    """

    def __init__(self, smooth_factor: float = 0.35):
        _ensure_model()
        base_opts = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
        opts = FaceLandmarkerOptions(
            base_options=base_opts,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = FaceLandmarker.create_from_options(opts)
        self.smooth_factor = smooth_factor
        self._prev_gx = 0.0
        self._prev_gy = 0.0

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _px(self, lm, idx, w, h):
        p = lm[idx]; return p.x * w, p.y * h

    def _iris_center(self, lm, indices, w, h):
        pts = [(lm[i].x * w, lm[i].y * h) for i in indices]
        return tuple(np.mean(pts, axis=0))

    def _gaze_ratio(self, iris, outer, inner, top, bottom):
        ew = abs(inner[0] - outer[0])
        eh = abs(bottom[1] - top[1])
        if ew < 1 or eh < 1:
            return 0.5, 0.5
        return (iris[0] - outer[0]) / ew, (iris[1] - top[1]) / eh

    def _ear(self, lm, ti, bi, oi, ii, w, h):
        t = self._px(lm, ti, w, h); b = self._px(lm, bi, w, h)
        o = self._px(lm, oi, w, h); i = self._px(lm, ii, w, h)
        vert = abs(b[1] - t[1]); horiz = abs(i[0] - o[0])
        return vert / horiz if horiz > 0 else 1.0

    def _direction(self, gx, gy):
        H, V = 0.18, 0.12
        h = "LEFT" if gx < -H else "RIGHT" if gx > H else "CENTER"
        v = "UP"   if gy < -V else "DOWN"  if gy > V else "CENTER"
        if h == "CENTER" and v == "CENTER": return "CENTER"
        if v == "CENTER": return h
        if h == "CENTER": return v
        return f"{v}-{h}"

    # ── Main processing ────────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Optional[GazeData]]:
        """
        Process one BGR webcam frame (already flipped for display).
        Returns (annotated_frame, GazeData | None).
        """
        h, w = frame.shape[:2]

        # MediaPipe needs RGB
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = MpImage(image_format=ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_img)
        out    = frame.copy()

        if not result.face_landmarks:
            cv2.putText(out, "No face — move closer or improve lighting",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 80, 255), 2)
            return out, None

        lm = result.face_landmarks[0]
        if len(lm) < 478:
            cv2.putText(out, "Iris not found — need face_landmarker.task model",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 80, 255), 2)
            return out, None

        # Iris centres
        l_iris = self._iris_center(lm, LEFT_IRIS,  w, h)
        r_iris = self._iris_center(lm, RIGHT_IRIS, w, h)

        # Eye corners
        lo = self._px(lm, LEFT_EYE_OUTER,  w, h); li = self._px(lm, LEFT_EYE_INNER,  w, h)
        lt = self._px(lm, LEFT_EYE_TOP,    w, h); lb = self._px(lm, LEFT_EYE_BOTTOM, w, h)
        ro = self._px(lm, RIGHT_EYE_OUTER, w, h); ri = self._px(lm, RIGHT_EYE_INNER, w, h)
        rt = self._px(lm, RIGHT_EYE_TOP,   w, h); rb = self._px(lm, RIGHT_EYE_BOTTOM,w, h)

        # Gaze ratios (0..1 in both axes) — only horizontal is used for gaze_x
        lh, _  = self._gaze_ratio(l_iris, lo, li, lt, lb)
        rh, _  = self._gaze_ratio(r_iris, ro, ri, rt, rb)
        avg_h  = (lh + rh) / 2

        # ── Horizontal gaze (iris position) ───────────────────────────────────
        # ⚠️  NEGATE X — landmark coords are in un-flipped space but the
        #     displayed frame is mirrored, so we negate to fix left/right swap.
        raw_x = -((avg_h - 0.5) * 2)

        # Exponential smoothing for X only
        gx = self.smooth_factor * self._prev_gx + (1 - self.smooth_factor) * raw_x
        self._prev_gx = gx

        # ── Blink / wink detection ─────────────────────────────────────────────
        ear_l = self._ear(lm, LEFT_EYE_TOP,  LEFT_EYE_BOTTOM,
                             LEFT_EYE_OUTER,  LEFT_EYE_INNER,  w, h)
        ear_r = self._ear(lm, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM,
                             RIGHT_EYE_OUTER, RIGHT_EYE_INNER, w, h)
        blink_l = ear_l < BLINK_THRESHOLD
        blink_r = ear_r < BLINK_THRESHOLD

        # ── Vertical gaze: wink-proportional speed to match horizontal ────────
        #
        #   Wink RIGHT eye only  →  UP
        #   Wink LEFT  eye only  →  DOWN
        #   Both open / both closed → no vertical movement
        #
        # Speed-matching problem: raw_x (horizontal) is a continuous iris-ratio
        # that peaks around ±0.35 on a hard side-look.  The old code snapped
        # raw_y to a fixed constant the instant a wink was detected, so vertical
        # always moved at the same speed no matter how lightly the eye closed —
        # making it 2-3× faster than horizontal in practice.
        #
        # Fix: treat the EAR drop as a continuous analog signal, exactly like
        # the iris ratio is for left/right.
        #   EAR_OPEN  ≈ 0.28  → eye fully open  → 0.0 (no movement)
        #   EAR_CLOSE = 0.20  → eye fully closed → MAX_RAW (full speed)
        # MAX_RAW is calibrated to match the typical peak of |raw_x| (~0.35),
        # so both axes reach the same velocity at full deflection.
        EAR_OPEN  = 0.28
        EAR_CLOSE = BLINK_THRESHOLD   # 0.20
        MAX_RAW   = 0.35              # matches typical peak magnitude of raw_x

        def _wink_mag(ear: float) -> float:
            if ear >= EAR_OPEN:
                return 0.0
            t = (EAR_OPEN - ear) / (EAR_OPEN - EAR_CLOSE)
            return max(0.0, min(1.0, t)) * MAX_RAW

        right_wink = blink_r and not blink_l
        left_wink  = blink_l and not blink_r

        if right_wink:
            raw_y = -_wink_mag(ear_r)   # UP   — proportional to closure depth
        elif left_wink:
            raw_y =  _wink_mag(ear_l)   # DOWN
        else:
            raw_y = 0.0

        # Same smoothing factor as X so both axes feel identical
        gy = self.smooth_factor * self._prev_gy + (1 - self.smooth_factor) * raw_y
        self._prev_gy = gy

        direction = self._direction(gx, gy)

        # ── Draw overlays ──────────────────────────────────────────────────────
        for pt in [l_iris, r_iris]:
            cv2.circle(out, (int(pt[0]), int(pt[1])), 4, (0, 255, 128), -1)
            cv2.circle(out, (int(pt[0]), int(pt[1])), 7, (0, 200, 100),  1)

        # Draw each eye box in a distinct colour to show wink state clearly:
        #   Teal   = open   |   Orange = wink/blink
        eye_data = [
            (lo, li, lt, lb, blink_l, "L"),
            (ro, ri, rt, rb, blink_r, "R"),
        ]
        for op, ip, tp, bp, is_closed, side in eye_data:
            x1 = int(min(op[0], ip[0]) - 5); y1 = int(min(tp[1], bp[1]) - 5)
            x2 = int(max(op[0], ip[0]) + 5); y2 = int(max(tp[1], bp[1]) + 5)
            color = (0, 140, 255) if is_closed else (0, 220, 255)   # orange vs teal
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2 if is_closed else 1)
            if is_closed:
                label = "DOWN" if side == "L" else "UP"
                cv2.putText(out, label, (x1, y1 - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        cv2.putText(out, f"Gaze: {direction}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 128), 2)
        cv2.putText(out, f"X:{gx:+.2f}  Y:{gy:+.2f}",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 220, 50), 1)

        # Hint labels bottom-left so the user always knows the wink mapping
        cv2.putText(out, "Wink R=UP  L=DOWN", (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)

        if blink_l and blink_r:
            cv2.putText(out, "BLINK", (w - 90, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 80, 255), 2)

        return out, GazeData(
            gaze_x=float(gx), gaze_y=float(gy), direction=direction,
            left_iris=l_iris, right_iris=r_iris,
            blink_left=blink_l, blink_right=blink_r,
        )

    def release(self):
        self._landmarker.close()
