import math


class GestureRecognizer:

    FINGER_TIPS = [8, 12, 16, 20]
    FINGER_PIPS = [6, 10, 14, 18]

    def distance(self, p1, p2):

        return math.sqrt(
            (p1.x - p2.x) ** 2 +
            (p1.y - p2.y) ** 2
        )

    def is_extended(self, landmarks, tip, pip):

        wrist = landmarks[0]

        tip_distance = self.distance(
            landmarks[tip],
            wrist
        )

        pip_distance = self.distance(
            landmarks[pip],
            wrist
        )

        return tip_distance > pip_distance * 1.15

    def get_finger_states(self, landmarks):

        states = []

        for tip, pip in zip(
            self.FINGER_TIPS,
            self.FINGER_PIPS
        ):

            states.append(
                self.is_extended(landmarks, tip, pip)
            )

        return states

    def recognize_hand(self, landmarks):

        index, middle, ring, pinky = self.get_finger_states(landmarks)

        if index and middle and not ring and not pinky:
            return "TWO_FINGERS"

        if all([index, middle, ring, pinky]):
            return "OPEN_PALM"

        if not any([index, middle, ring, pinky]):
            return "FIST"

        return "UNKNOWN"

    def recognize(self, results):

        if not results.hand_landmarks:
            return []

        return [
            self.recognize_hand(hand)
            for hand in results.hand_landmarks
        ]
