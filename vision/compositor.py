import cv2
import numpy as np


class Compositor:

    def __init__(self):
        self.shape = None
        self.background = None
        self.alpha_3ch = None
        self.inverse_alpha_3ch = None
        self.person_buf = None
        self.background_buf = None
        self.composite_buf = None

    def _initialize(self, frame, background):

        height, width = frame.shape[:2]
        self.shape = (height, width)

        if background.shape[:2] != (height, width):
            background = cv2.resize(
                background,
                (width, height),
                interpolation=cv2.INTER_LINEAR
            )

        self.background = np.ascontiguousarray(background)

        self.alpha_3ch = np.empty(
            (height, width, 3),
            dtype=np.float32
        )

        self.inverse_alpha_3ch = np.empty_like(
            self.alpha_3ch
        )

        self.person_buf = np.empty((height, width, 3), dtype=np.uint8)
        self.background_buf = np.empty((height, width, 3), dtype=np.uint8)
        self.composite_buf = np.empty((height, width, 3), dtype=np.uint8)

    def render(self, frame, alpha, background):

        if self.shape != frame.shape[:2]:
            self._initialize(frame, background)

        if alpha.dtype != np.float32 or not alpha.flags.c_contiguous:
            alpha = np.ascontiguousarray(alpha, dtype=np.float32)

        # Construct three-channel alpha without strided Python slicing
        cv2.merge((alpha, alpha, alpha), self.alpha_3ch)

        cv2.subtract(
            1.0,
            self.alpha_3ch,
            dst=self.inverse_alpha_3ch
        )

        # Foreground
        cv2.multiply(
            frame,
            self.alpha_3ch,
            dst=self.person_buf,
            dtype=cv2.CV_8U
        )

        # Background
        cv2.multiply(
            self.background,
            self.inverse_alpha_3ch,
            dst=self.background_buf,
            dtype=cv2.CV_8U
        )

        # Final composite
        cv2.add(
            self.person_buf,
            self.background_buf,
            dst=self.composite_buf
        )

        return self.person_buf, self.composite_buf