from collections import deque, Counter
import time


class GestureStabilizer:

    def __init__(self, window_size=8, threshold=6):

        self.history = deque(maxlen=window_size)
        self.threshold = threshold

    def update(self, gesture):

        self.history.append(gesture)

        if len(self.history) < self.history.maxlen:
            return "UNKNOWN"

        counts = Counter(self.history)

        candidate, count = counts.most_common(1)[0]

        if candidate != "UNKNOWN" and count >= self.threshold:
            return candidate

        return "UNKNOWN"

    def reset(self):
        self.history.clear()


class GestureTrigger:
    """Debounces hand gestures and enforces a cooldown before triggering effects."""

    def __init__(
        self,
        window_size=8,
        threshold=6,
        cooldown_seconds=1.5,
        clock=time.perf_counter,
    ):
        self.stabilizer = GestureStabilizer(
            window_size=window_size,
            threshold=threshold,
        )
        self.cooldown_seconds = float(cooldown_seconds)
        self._clock = clock
        self._last_trigger_time = -float("inf")
        self.last_stable_gesture = "UNKNOWN"

    def update(self, gestures, effect_controller, now=None):
        """Process recognized gestures and trigger vanish/appear when valid.

        Returns the stabilized gesture name (`"FIST"`, `"OPEN_PALM"`, etc. or `"UNKNOWN"`).
        """
        raw_gesture = "UNKNOWN"
        if gestures:
            for g in gestures:
                if g != "UNKNOWN":
                    raw_gesture = g
                    break

        stable = self.stabilizer.update(raw_gesture)
        self.last_stable_gesture = stable

        if stable == "UNKNOWN":
            return stable

        current_time = self._clock() if now is None else float(now)
        if (current_time - self._last_trigger_time) < self.cooldown_seconds:
            return stable

        triggered = False
        if stable == "FIST":
            triggered = effect_controller.trigger_vanish(now=current_time)
        elif stable == "OPEN_PALM":
            triggered = effect_controller.trigger_appear(now=current_time)

        if triggered:
            self._last_trigger_time = current_time
            self.stabilizer.reset()

        return stable

    def reset(self):
        self.stabilizer.reset()
        self._last_trigger_time = -float("inf")
        self.last_stable_gesture = "UNKNOWN"