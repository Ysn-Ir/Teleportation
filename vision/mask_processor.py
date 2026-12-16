import numpy as np
import cv2


class MaskProcessor:

    def __init__(self, smoothing=0.65):

        self.smoothing = smoothing
        self.previous_alpha = None
        self._clipped = None

    def process(self, alpha):

        if self._clipped is None or self._clipped.shape != alpha.shape:
            self._clipped = np.empty_like(alpha, dtype=np.float32)

        np.clip(alpha, 0.0, 1.0, out=self._clipped)

        if self.previous_alpha is None or self.previous_alpha.shape != alpha.shape:
            self.previous_alpha = self._clipped.copy()
            return self.previous_alpha

        cv2.addWeighted(
            self._clipped,
            self.smoothing,
            self.previous_alpha,
            1.0 - self.smoothing,
            0.0,
            dst=self.previous_alpha
        )

        return self.previous_alpha

    def reset(self):
        self.previous_alpha = None
        self._clipped = None