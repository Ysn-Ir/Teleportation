import cv2
import numpy as np


class BackgroundCapture:

    def __init__(self, initial_background):
        self.background = initial_background.copy()

        self.capture_canvas = None
        self.capturing = False
        self.coverage = 0.0

        self.valid_mask = None

    def start(self):
        h, w = self.background.shape[:2]

        self.capture_canvas = self.background.copy()
        self.valid_mask = np.zeros((h, w), dtype=np.uint8)

        self.capturing = True
        self.coverage = 0.0

        print("[Background] Capture started. Move around!")

    def add_frame(self, frame, alpha):

        if not self.capturing:
            return

        h, w = self.background.shape[:2]

        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))

        if alpha.shape[:2] != (h, w):
            alpha = cv2.resize(
                alpha,
                (w, h),
                interpolation=cv2.INTER_LINEAR
            )

        # Pixels confidently classified as background.
        background_pixels = alpha < 0.05

        # Update only pixels known to be background.
        self.capture_canvas[background_pixels] = frame[background_pixels]

        self.valid_mask[background_pixels] = 255

        self.coverage = (
            np.count_nonzero(self.valid_mask) /
            self.valid_mask.size
        )

    def finish(self):

        if not self.capturing:
            return

        self.background = self.capture_canvas.copy()

        self.capturing = False

        cv2.imwrite(
            "assets/captured_background.jpg",
            self.background
        )

        print(
            f"[Background] Capture complete. "
            f"Coverage: {self.coverage * 100:.1f}%"
        )

        print("[Background] Saved to assets/captured_background.jpg")

    def cancel(self):

        self.capturing = False
        self.capture_canvas = None
        self.valid_mask = None

        print("[Background] Capture cancelled.")

    def get_background(self):

        return self.background