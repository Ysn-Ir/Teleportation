import threading
import time
import cv2

from vision.hand_tracker import HandTrack
from gestures.gesture_recognizer import GestureRecognizer


class HandTrackingWorker:

    def __init__(self):
        self.tracker = HandTrack()
        self.recognizer = GestureRecognizer()

        self.condition = threading.Condition()
        self.running = False
        self.thread = None

        self.input_frame = None
        self.input_frame_id = -1

        self.latest_result = None
        self.fps = 0.0
        self._fps_count = 0
        self._fps_timer = time.perf_counter()

    def start(self):
        self.running = True
        self.thread = threading.Thread(
            target=self._process_loop,
            daemon=True
        )
        self.thread.start()

    def submit_frame(self, frame, frame_id):
        with self.condition:
            self.input_frame = frame
            self.input_frame_id = frame_id
            self.condition.notify()

    def _process_loop(self):

        while True:

            with self.condition:

                while self.running and self.input_frame is None:
                    self.condition.wait()

                if not self.running:
                    break

                frame = self.input_frame
                frame_id = self.input_frame_id

                self.input_frame = None

            try:
                start = time.perf_counter()

                tracking_frame = cv2.resize(
                    frame,
                    (640, 360),
                    interpolation=cv2.INTER_LINEAR
                )

                results = self.tracker.detect(tracking_frame)
                gestures = self.recognizer.recognize(results)

                processing_ms = (
                    time.perf_counter() - start
                ) * 1000

                packet = {
                    "frame_id": frame_id,
                    "results": results,
                    "gestures": gestures,
                    "processing_ms": processing_ms
                }

                with self.condition:
                    self.latest_result = packet

                self._fps_count += 1
                now = time.perf_counter()
                elapsed = now - self._fps_timer
                if elapsed >= 1.0:
                    self.fps = self._fps_count / elapsed
                    self._fps_count = 0
                    self._fps_timer = now

            except Exception as error:
                print(f"[Hands] Error: {error}")

    def read_latest(self):
        with self.condition:
            if self.latest_result is None:
                return None

            return self.latest_result

    def stop(self):

        with self.condition:
            self.running = False
            self.condition.notify_all()

        if self.thread:
            self.thread.join(timeout=10)

        self.tracker.close()
        print("[Hands] Worker stopped.")