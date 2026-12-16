import cv2
import time


class CameraManager:

    def __init__(self, camera_id=0, width=1280, height=720):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.cap = None

    def start(self):

        self.cap = cv2.VideoCapture(
            self.camera_id,
            cv2.CAP_DSHOW
        )

        if not self.cap.isOpened():
            raise RuntimeError("Could not open webcam")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        self.cap.set(cv2.CAP_PROP_FPS, 30)

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        print("Camera diagnostics:")
        print("Resolution:",
              self.cap.get(cv2.CAP_PROP_FRAME_WIDTH),
              "x",
              self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print("Requested FPS:",
              self.cap.get(cv2.CAP_PROP_FPS))

        print("Backend:",
              self.cap.getBackendName())

    def read(self):

        if self.cap is None:
            raise RuntimeError("Camera has not been started")

        start = time.perf_counter()

        ret, frame = self.cap.read()

        elapsed = (time.perf_counter() - start) * 1000

        if not ret:
            return None

        return cv2.flip(frame, 1)

    def release(self):

        if self.cap:
            self.cap.release()
            self.cap = None