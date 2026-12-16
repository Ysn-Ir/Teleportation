import threading
import time
from collections import deque

from camera.camera_manager import CameraManager


class CameraWorker:

    def __init__(self, buffer_size=90):

        self.camera = CameraManager()

        self.lock = threading.Lock()
        self.running = threading.Event()
        self.thread = None

        self.latest_frame = None
        self.frame_id = 0

        # Store recent frames with their IDs (O(1) lookup via dict)
        self.frame_buffer = deque(maxlen=buffer_size)
        self.frame_map = {}
        self.listeners = []

        self._fps_lock = threading.Lock()
        self._fps_count = 0
        self._fps_timer = time.perf_counter()
        self.fps = 0.0

    def register_listener(self, callback):
        with self.lock:
            self.listeners.append(callback)

    def start(self):

        self.camera.start()

        self.running.set()

        self.thread = threading.Thread(
            target=self._capture_loop,
            daemon=True
        )

        self.thread.start()

    def _capture_loop(self):

        while self.running.is_set():

            frame = self.camera.read()

            if frame is None:
                continue

            with self.lock:

                self.frame_id += 1
                current_id = self.frame_id
                self.latest_frame = frame

                if len(self.frame_buffer) == self.frame_buffer.maxlen:
                    evicted_id, _ = self.frame_buffer[0]
                    self.frame_map.pop(evicted_id, None)

                self.frame_buffer.append((current_id, frame))
                self.frame_map[current_id] = frame
                listeners = list(self.listeners)

            for listener in listeners:
                listener(frame, current_id)

            with self._fps_lock:
                self._fps_count += 1
                now = time.perf_counter()
                elapsed = now - self._fps_timer
                if elapsed >= 1.0:
                    self.fps = self._fps_count / elapsed
                    self._fps_count = 0
                    self._fps_timer = now

    def read_latest(self, copy=False):

        with self.lock:

            if self.latest_frame is None:
                return None, -1

            frame = self.latest_frame.copy() if copy else self.latest_frame
            return frame, self.frame_id

    def read_frame(self, target_frame_id, copy=False):

        with self.lock:

            frame = self.frame_map.get(target_frame_id)
            if frame is None:
                return None

            return frame.copy() if copy else frame

    def stop(self):

        self.running.clear()

        if self.thread is not None:
            self.thread.join(timeout=2)

        self.camera.release()