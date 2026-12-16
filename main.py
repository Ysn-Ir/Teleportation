import cv2 
from camera.camera_manager import CameraManager 
from vision.hand_tracker import HandTrack
from gestures.gesture_recognizer import GestureRecognizer
def main():
    camera=CameraManager()
    tracker=HandTrack()
    recognizer=GestureRecognizer()

    try:
        camera.start()

        while True:
            frame=camera.read()

            if frame is None :
                continue

            results=tracker.detect(frame)

            frame=tracker.draw(frame,results)

            gestures=recognizer.recognize(results)
            
            for i, gesture in enumerate(gestures):

                cv2.putText(
                    frame,
                    gesture,
                    (30, 50 + i * 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

            cv2.imshow("Camera",frame)

            if cv2.waitKey(1) & 0xFF==ord('q'):
                break

    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__=="__main__":
    main()