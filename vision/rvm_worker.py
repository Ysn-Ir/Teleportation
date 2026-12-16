import threading
import time

from vision.rvm_segmenter import PersonSegmenter


class RVMWorker:

    def __init__(self):

        self.segmenter = PersonSegmenter(
            model_path="models/rvm_mobilenetv3_fp16.torchscript",
            downsample_ratio=0.25
        )

        self.condition = threading.Condition()

        self.running = False
        self.thread = None

        self.input_frame = None
        self.input_frame_id = -1

        self.latest_result = None
        self.result_event = threading.Event()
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

                alpha = self.segmenter.segment(frame)

                processing_ms = (
                    time.perf_counter() - start
                ) * 1000

                packet = {
                    "frame_id": frame_id,
                    "alpha": alpha,
                    "processing_ms": processing_ms
                }

                with self.condition:
                    self.latest_result = packet
                    self.result_event.set()

                self._fps_count += 1
                now = time.perf_counter()
                elapsed = now - self._fps_timer
                if elapsed >= 1.0:
                    self.fps = self._fps_count / elapsed
                    self._fps_count = 0
                    self._fps_timer = now

            except Exception as error:
                print(f"[RVM] Error: {error}")

    def wait_for_result(self, timeout=0.05):
        triggered = self.result_event.wait(timeout=timeout)
        if triggered:
            self.result_event.clear()
        return triggered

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

        self.segmenter.close()

        print("[RVM] Worker stopped.")