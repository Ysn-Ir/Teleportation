import cv2
import numpy as np


class MaskProcessor:

    def __init__(self, alpha=0.65, threshold=0.5):

        self.alpha = alpha
        self.threshold = threshold

        self.previous_mask = None

        self.kernel = np.ones((3, 3), np.uint8)

    def process(self, mask):

        if mask is None:
            return None

        # Ensure float32 representation
        mask = mask.astype(np.float32)

        # Spatial smoothing
        mask = cv2.GaussianBlur(
            mask,
            (7, 7),
            0
        )

        # Temporal smoothing
        if self.previous_mask is None:

            smoothed = mask

        else:

            smoothed = cv2.addWeighted(
                mask,
                self.alpha,
                self.previous_mask,
                1 - self.alpha,
                0
            )

        self.previous_mask = smoothed.copy()

        # Convert confidence mask to binary mask
        binary = (
            smoothed > self.threshold
        ).astype(np.uint8) * 255

        # Remove small foreground noise
        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            self.kernel
        )

        # Fill small holes
        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            self.kernel
        )

        return binary

    def reset(self):

        self.previous_mask = None
