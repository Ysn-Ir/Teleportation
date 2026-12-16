import cv2

class CameraManager:
    def __init__(self,camera_id=0,width=1280,height=780):
        self.camera_id=camera_id
        self.width=width
        self.height=height

        self.cap=None

    def start(self):
        self.cap=cv2.VideoCapture(self.camera_id)

        if not self.cap.isOpened():
            raise RuntimeError("Couldnt Open the camera/webcam")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT,self.height)

    def read(self):
        if self.cap is None:
            raise RuntimeError("Camera has not started")

        ret,frame=self.cap.read()

        if not ret:
            return None

        return cv2.flip(frame,1)

    def release(self):
        if self.cap:
            self.cap.release()
            self.cap=None
    