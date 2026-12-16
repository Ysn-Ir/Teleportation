import math
from typing import List, Optional, Tuple
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np


# MediaPipe FaceLandmarker 478-point indices
LEFT_IRIS = (468, 469, 470, 471, 472)
RIGHT_IRIS = (473, 474, 475, 476, 477)

LEFT_EYE_CONTOUR = (
    33, 7, 163, 144, 145, 153, 154, 155,
    133, 173, 157, 158, 159, 160, 161, 246,
)
RIGHT_EYE_CONTOUR = (
    362, 382, 381, 380, 374, 373, 390, 249,
    263, 466, 388, 387, 386, 385, 384, 398,
)


def _create_sharingan_iris_sprite(size: int = 128) -> np.ndarray:
    """Create a crisp RGBA Sharingan iris sprite (crimson iris, pupil, 3 tomoe)."""
    sprite = np.zeros((size, size, 4), dtype=np.uint8)
    cx = cy = size / 2.0
    radius = size * 0.46

    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    dist = np.sqrt(dx * dx + dy * dy)
    norm_r = dist / radius

    # Base crimson iris with radial shading
    in_iris = norm_r <= 1.0
    bgr = np.zeros((size, size, 3), dtype=np.uint8)
    # Dark outer limbal ring -> bright crimson mid-iris -> slightly darker inner
    red_val = np.clip(215.0 - 95.0 * (norm_r ** 2.2), 40.0, 225.0)
    bgr[in_iris, 2] = red_val[in_iris].astype(np.uint8)
    bgr[in_iris, 1] = 10
    bgr[in_iris, 0] = 12

    sprite[:, :, :3] = bgr
    # Soft anti-aliased outer iris edge
    alpha = np.clip((1.0 - norm_r) * (radius * 0.35), 0.0, 1.0) * 245.0
    sprite[:, :, 3] = alpha.astype(np.uint8)

    # Outer dark limbal ring
    cv2.circle(
        sprite,
        (int(cx), int(cy)),
        int(radius * 0.96),
        (12, 10, 28, 250),
        max(1, int(size * 0.045)),
        cv2.LINE_AA,
    )

    # Thin inner tomoe ring
    ring_r = int(radius * 0.54)
    cv2.circle(
        sprite,
        (int(cx), int(cy)),
        ring_r,
        (14, 10, 18, 220),
        max(1, int(size * 0.025)),
        cv2.LINE_AA,
    )

    # Central pupil
    cv2.circle(
        sprite,
        (int(cx), int(cy)),
        max(2, int(radius * 0.22)),
        (10, 8, 12, 255),
        -1,
        cv2.LINE_AA,
    )

    # Three tomoe evenly spaced at 120 degrees
    tomoe_r = max(2, int(radius * 0.115))
    for k in range(3):
        theta = k * (2.0 * math.pi / 3.0) - math.pi / 2.0
        tx = cx + math.cos(theta) * ring_r
        ty = cy + math.sin(theta) * ring_r
        cv2.circle(
            sprite,
            (int(round(tx)), int(round(ty))),
            tomoe_r,
            (10, 8, 12, 255),
            -1,
            cv2.LINE_AA,
        )
        # Curved tail pointing along the ring
        tail_theta = theta + 0.30
        tail_x = cx + math.cos(tail_theta) * (ring_r * 0.98)
        tail_y = cy + math.sin(tail_theta) * (ring_r * 0.98)
        cv2.line(
            sprite,
            (int(round(tx)), int(round(ty))),
            (int(round(tail_x)), int(round(tail_y))),
            (10, 8, 12, 255),
            max(1, int(tomoe_r * 0.85)),
            cv2.LINE_AA,
        )

    return sprite


class SharinganEyeOverlay:
    """Tracks the user's real eyes with MediaPipe FaceLandmarker and renders
    rotating Sharingan irises masked cleanly inside the open eye contours.
    """

    def __init__(self, model_path: str = "models/face_landmarker.task"):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        self._timestamp = 0
        self._base_sprite = _create_sharingan_iris_sprite(128)
        self._last_eyes: Optional[List[Tuple[int, int, int, np.ndarray]]] = None

    def detect_eyes(
        self, frame: np.ndarray
    ) -> Optional[List[Tuple[int, int, int, np.ndarray]]]:
        """Detect left/right iris centers, radii, and eye contour polygons."""
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._timestamp += 33
        result = self.detector.detect_for_video(mp_image, self._timestamp)
        if not result.face_landmarks:
            self._last_eyes = None
            return None

        landmarks = result.face_landmarks[0]
        if len(landmarks) < 478:
            self._last_eyes = None
            return None

        eyes: List[Tuple[int, int, int, np.ndarray]] = []
        for iris_ids, contour_ids in (
            (LEFT_IRIS, LEFT_EYE_CONTOUR),
            (RIGHT_IRIS, RIGHT_EYE_CONTOUR),
        ):
            center_lm = landmarks[iris_ids[0]]
            cx = int(round(center_lm.x * w))
            cy = int(round(center_lm.y * h))

            # Estimate iris radius from outer iris landmarks
            dists = [
                math.hypot(
                    (landmarks[idx].x - center_lm.x) * w,
                    (landmarks[idx].y - center_lm.y) * h,
                )
                for idx in iris_ids[1:]
            ]
            iris_r = max(4, int(round(sum(dists) / len(dists) * 1.15)))

            contour = np.array(
                [
                    [int(round(landmarks[idx].x * w)), int(round(landmarks[idx].y * h))]
                    for idx in contour_ids
                ],
                dtype=np.int32,
            )
            eyes.append((cx, cy, iris_r, contour))

        self._last_eyes = eyes
        return eyes

    def apply(
        self,
        frame: np.ndarray,
        intensity: float = 1.0,
        rotation_deg: float = 0.0,
        detect: bool = True,
    ) -> np.ndarray:
        """Overlay Sharingan irises onto `frame` (returns modified copy if active)."""
        if intensity <= 0.01:
            return frame

        eyes = self.detect_eyes(frame) if detect else self._last_eyes
        if not eyes:
            return frame

        out = frame.copy()
        h, w = out.shape[:2]

        # Rotate base 128x128 sprite
        rot_mat = cv2.getRotationMatrix2D((64.0, 64.0), rotation_deg, 1.0)
        rotated = cv2.warpAffine(
            self._base_sprite,
            rot_mat,
            (128, 128),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )

        clamped_intensity = max(0.0, min(1.0, float(intensity)))

        for cx, cy, iris_r, contour in eyes:
            d = iris_r * 2
            if d < 6:
                continue

            x1 = max(0, cx - iris_r)
            y1 = max(0, cy - iris_r)
            x2 = min(w, cx - iris_r + d)
            y2 = min(h, cy - iris_r + d)
            if x1 >= x2 or y1 >= y2:
                continue

            iris_patch = cv2.resize(rotated, (d, d), interpolation=cv2.INTER_AREA)

            # Build soft eye-contour mask in patch coordinates
            eye_mask = np.zeros((d, d), dtype=np.uint8)
            local_contour = contour.copy()
            local_contour[:, 0] -= cx - iris_r
            local_contour[:, 1] -= cy - iris_r
            cv2.fillPoly(eye_mask, [local_contour], 255)
            eye_mask = cv2.GaussianBlur(eye_mask, (3, 3), 0.8)

            sx1, sy1 = x1 - (cx - iris_r), y1 - (cy - iris_r)
            sx2, sy2 = x2 - (cx - iris_r), y2 - (cy - iris_r)

            patch_bgr = iris_patch[sy1:sy2, sx1:sx2, :3]
            patch_a = iris_patch[sy1:sy2, sx1:sx2, 3].astype(np.float32) * (1.0 / 255.0)
            mask_a = eye_mask[sy1:sy2, sx1:sx2].astype(np.float32) * (1.0 / 255.0)

            alpha = (patch_a * mask_a * clamped_intensity)[:, :, None]
            dest = out[y1:y2, x1:x2]
            dest[:] = (dest.astype(np.float32) * (1.0 - alpha) + patch_bgr.astype(np.float32) * alpha).astype(np.uint8)

        return out

    def close(self) -> None:
        self.detector.close()
