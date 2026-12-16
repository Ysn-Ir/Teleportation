from collections import deque, Counter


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