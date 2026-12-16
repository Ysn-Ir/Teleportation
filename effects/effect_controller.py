from dataclasses import dataclass
from enum import Enum, auto
import time
from typing import Callable, Optional


class EffectState(Enum):
    """Lifecycle states for a disappearance/reappearance visual effect."""

    IDLE = auto()
    VANISHING = auto()
    INVISIBLE = auto()
    APPEARING = auto()


@dataclass(frozen=True)
class EffectSnapshot:
    """Immutable view of the effect controller's current state and parameters."""

    state: EffectState
    progress: float
    opacity: float

    @property
    def is_animating(self) -> bool:
        return self.state in (EffectState.VANISHING, EffectState.APPEARING)

    @property
    def is_visible(self) -> bool:
        return self.opacity > 0.0


class EffectController:
    """Manages effect lifecycle, timing, progress, and state transitions.

    Independent of OpenCV and MediaPipe. Uses monotonic time by default so
    animation progression is decoupled from inference/rendering frame rate.
    """

    def __init__(
        self,
        vanish_duration: float = 1.0,
        appear_duration: float = 1.0,
        easing: Optional[Callable[[float], float]] = None,
        clock: Callable[[], float] = time.perf_counter,
    ):
        if vanish_duration <= 0.0:
            raise ValueError("vanish_duration must be positive")
        if appear_duration <= 0.0:
            raise ValueError("appear_duration must be positive")

        self.vanish_duration = float(vanish_duration)
        self.appear_duration = float(appear_duration)
        self.easing = easing
        self._clock = clock

        self._state = EffectState.IDLE
        self._state_start_time = self._clock()
        self._progress = 0.0
        self._opacity = 1.0

    @property
    def state(self) -> EffectState:
        return self._state

    @property
    def progress(self) -> float:
        return self._progress

    @property
    def opacity(self) -> float:
        return self._opacity

    def can_vanish(self) -> bool:
        """Return True only when a vanish transition can be started."""
        return self._state == EffectState.IDLE

    def can_appear(self) -> bool:
        """Return True only when an appear transition can be started."""
        return self._state == EffectState.INVISIBLE

    def trigger_vanish(self, now: Optional[float] = None) -> bool:
        """Start the disappearance animation if currently IDLE.

        Returns True if accepted, False if ignored (e.g. already animating or invisible).
        """
        if not self.can_vanish():
            return False

        self._state = EffectState.VANISHING
        self._state_start_time = self._clock() if now is None else float(now)
        self._progress = 0.0
        self._opacity = 1.0
        return True

    def trigger_appear(self, now: Optional[float] = None) -> bool:
        """Start the reappearance animation if currently INVISIBLE.

        Returns True if accepted, False if ignored (e.g. already animating or idle).
        """
        if not self.can_appear():
            return False

        self._state = EffectState.APPEARING
        self._state_start_time = self._clock() if now is None else float(now)
        self._progress = 0.0
        self._opacity = 0.0
        return True

    def reset(self, now: Optional[float] = None) -> None:
        """Immediately return the controller to IDLE."""
        self._state = EffectState.IDLE
        self._state_start_time = self._clock() if now is None else float(now)
        self._progress = 0.0
        self._opacity = 1.0

    def update(self, now: Optional[float] = None) -> EffectSnapshot:
        """Advance time-based animation progress and return the current snapshot."""
        current_time = self._clock() if now is None else float(now)

        if self._state == EffectState.IDLE:
            self._progress = 0.0
            self._opacity = 1.0

        elif self._state == EffectState.INVISIBLE:
            self._progress = 1.0
            self._opacity = 0.0

        elif self._state == EffectState.VANISHING:
            raw_progress = (current_time - self._state_start_time) / self.vanish_duration
            raw_progress = max(0.0, min(1.0, raw_progress))
            eased = self._apply_easing(raw_progress)
            self._progress = raw_progress
            self._opacity = max(0.0, min(1.0, 1.0 - eased))

            if raw_progress >= 1.0:
                self._state = EffectState.INVISIBLE
                self._state_start_time = current_time
                self._progress = 1.0
                self._opacity = 0.0

        elif self._state == EffectState.APPEARING:
            raw_progress = (current_time - self._state_start_time) / self.appear_duration
            raw_progress = max(0.0, min(1.0, raw_progress))
            eased = self._apply_easing(raw_progress)
            self._progress = raw_progress
            self._opacity = max(0.0, min(1.0, eased))

            if raw_progress >= 1.0:
                self._state = EffectState.IDLE
                self._state_start_time = current_time
                self._progress = 0.0
                self._opacity = 1.0

        return self.snapshot()

    def snapshot(self) -> EffectSnapshot:
        """Return an immutable snapshot without advancing time."""
        return EffectSnapshot(
            state=self._state,
            progress=self._progress,
            opacity=self._opacity,
        )

    def _apply_easing(self, t: float) -> float:
        if self.easing is None:
            return t
        return float(self.easing(t))
