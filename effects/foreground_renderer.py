from dataclasses import dataclass
from typing import Callable, Optional, Tuple
import cv2
import numpy as np


ForegroundTransform = Callable[
    [np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray],
]
OverlayCompositor = Callable[
    [np.ndarray, np.ndarray, np.ndarray],
    Optional[np.ndarray],
]


@dataclass(frozen=True)
class ForegroundRenderResult:
    """Outputs produced by ForegroundRenderer without mutating inputs."""

    foreground: np.ndarray
    composite: np.ndarray
    effective_alpha: np.ndarray


class ForegroundRenderer:
    """Non-destructive effect-aware foreground extractor and compositor.

    Separates foreground from background, applies opacity scaling and optional
    foreground transformations on working buffers, and composites over the
    background while preserving the original camera frame and alpha matte.
    """

    def __init__(self):
        self._shape: Optional[Tuple[int, int]] = None
        self._background: Optional[np.ndarray] = None
        self._background_src_id: Optional[int] = None

        self._effective_alpha: Optional[np.ndarray] = None
        self._alpha_3ch: Optional[np.ndarray] = None
        self._inverse_alpha_3ch: Optional[np.ndarray] = None
        self._person_buf: Optional[np.ndarray] = None
        self._background_buf: Optional[np.ndarray] = None
        self._composite_buf: Optional[np.ndarray] = None

    def _initialize(self, frame: np.ndarray, background: np.ndarray) -> None:
        height, width = frame.shape[:2]
        self._shape = (height, width)

        self._update_background(background, height, width)

        self._effective_alpha = np.empty((height, width), dtype=np.float32)
        self._alpha_3ch = np.empty((height, width, 3), dtype=np.float32)
        self._inverse_alpha_3ch = np.empty_like(self._alpha_3ch)
        self._person_buf = np.empty((height, width, 3), dtype=np.uint8)
        self._background_buf = np.empty((height, width, 3), dtype=np.uint8)
        self._composite_buf = np.empty((height, width, 3), dtype=np.uint8)

    def _update_background(
        self, background: np.ndarray, height: int, width: int
    ) -> None:
        bg_id = id(background)
        if self._background is not None and self._background_src_id == bg_id:
            return

        if background.shape[:2] != (height, width):
            background = cv2.resize(
                background,
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )

        self._background = np.ascontiguousarray(background)
        self._background_src_id = bg_id

    def prepare_alpha(
        self, alpha: np.ndarray, opacity: float = 1.0
    ) -> np.ndarray:
        """Compute effective alpha in a working buffer without modifying `alpha`."""
        if alpha.dtype != np.float32 or not alpha.flags.c_contiguous:
            alpha = np.ascontiguousarray(alpha, dtype=np.float32)

        clamped_opacity = max(0.0, min(1.0, float(opacity)))

        if clamped_opacity <= 0.0:
            self._effective_alpha.fill(0.0)
        elif clamped_opacity >= 1.0:
            np.clip(alpha, 0.0, 1.0, out=self._effective_alpha)
        else:
            np.clip(alpha, 0.0, 1.0, out=self._effective_alpha)
            cv2.multiply(
                self._effective_alpha,
                clamped_opacity,
                dst=self._effective_alpha,
            )

        return self._effective_alpha

    def extract_foreground(
        self,
        frame: np.ndarray,
        alpha: np.ndarray,
        opacity: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract foreground into internal buffer, preserving original inputs."""
        height, width = frame.shape[:2]
        if (
            self._effective_alpha is None
            or self._effective_alpha.shape != (height, width)
        ):
            self._effective_alpha = np.empty((height, width), dtype=np.float32)
            self._alpha_3ch = np.empty((height, width, 3), dtype=np.float32)
            self._person_buf = np.empty((height, width, 3), dtype=np.uint8)

        eff_alpha = self.prepare_alpha(alpha, opacity=opacity)
        if opacity <= 0.0:
            self._person_buf.fill(0)
            return self._person_buf, eff_alpha

        cv2.merge((eff_alpha, eff_alpha, eff_alpha), self._alpha_3ch)
        cv2.multiply(frame, self._alpha_3ch, dst=self._person_buf, dtype=cv2.CV_8U)
        return self._person_buf, eff_alpha

    def render(
        self,
        frame: np.ndarray,
        alpha: np.ndarray,
        background: np.ndarray,
        opacity: float = 1.0,
        transform: Optional[ForegroundTransform] = None,
        overlay: Optional[OverlayCompositor] = None,
    ) -> ForegroundRenderResult:
        """Render foreground and background composite with optional effect hooks.

        Args:
            frame: Original BGR camera frame (never mutated).
            alpha: Original float32 alpha matte in [0.0, 1.0] (never mutated).
            background: Replacement BGR background image.
            opacity: Foreground opacity multiplier in [0.0, 1.0].
            transform: Optional callable `(fg_frame, eff_alpha) -> (tx_frame, tx_alpha)`
                for spatial/visual transformations on the foreground.
            overlay: Optional callable `(composite, fg_frame, eff_alpha) -> composite`
                for rendering particles/crows over the composite.
        """
        if self._shape != frame.shape[:2]:
            self._initialize(frame, background)
        else:
            height, width = self._shape
            self._update_background(background, height, width)

        clamped_opacity = max(0.0, min(1.0, float(opacity)))
        eff_alpha = self.prepare_alpha(alpha, opacity=clamped_opacity)

        if clamped_opacity <= 0.0 and transform is None:
            self._person_buf.fill(0)
            np.copyto(self._composite_buf, self._background)
            if overlay is not None:
                updated = overlay(self._composite_buf, frame, eff_alpha)
                if updated is not None:
                    self._composite_buf = updated
            return ForegroundRenderResult(
                foreground=self._person_buf,
                composite=self._composite_buf,
                effective_alpha=eff_alpha,
            )

        fg_frame = frame
        if transform is not None:
            fg_frame, tx_alpha = transform(frame, eff_alpha.copy())
            if tx_alpha.dtype != np.float32 or not tx_alpha.flags.c_contiguous:
                tx_alpha = np.ascontiguousarray(tx_alpha, dtype=np.float32)
            np.clip(tx_alpha, 0.0, 1.0, out=self._effective_alpha)
            eff_alpha = self._effective_alpha

        cv2.merge((eff_alpha, eff_alpha, eff_alpha), self._alpha_3ch)
        cv2.subtract(1.0, self._alpha_3ch, dst=self._inverse_alpha_3ch)

        cv2.multiply(
            fg_frame,
            self._alpha_3ch,
            dst=self._person_buf,
            dtype=cv2.CV_8U,
        )
        cv2.multiply(
            self._background,
            self._inverse_alpha_3ch,
            dst=self._background_buf,
            dtype=cv2.CV_8U,
        )
        cv2.add(
            self._person_buf,
            self._background_buf,
            dst=self._composite_buf,
        )

        if overlay is not None:
            updated = overlay(self._composite_buf, fg_frame, eff_alpha)
            if updated is not None:
                self._composite_buf = updated

        return ForegroundRenderResult(
            foreground=self._person_buf,
            composite=self._composite_buf,
            effective_alpha=eff_alpha,
        )
