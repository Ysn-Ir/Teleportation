import cv2 
from camera.camera_manager import CameraManager 
from vision.hand_tracker import HandTrack

def main():
    camera=CameraManager()
    tracker=HandTrack()
    try:
        camera.start()

        while True:
            frame=camera.read()

            if frame is None :
                continue

            results=tracker.detect(frame)

            frame=tracker.draw(frame,results)

            cv2.imshow("Camera",frame)

            if cv2.waitKey(1) & 0xFF==ord('q'):
                break

    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__=="__main__":
    main()