import cv2 
import numpy as np
from camera.camera_manager import CameraManager 
from vision.hand_tracker import HandTrack
from gestures.gesture_recognizer import GestureRecognizer
from vision.person_segmenter import PersonSegmenter
def main():
    camera=CameraManager()
    tracker=HandTrack()
    recognizer=GestureRecognizer()
    segmenter=PersonSegmenter()

    try:
        camera.start()

        while True:
            frame=camera.read()

            if frame is None :
                continue

            results=tracker.detect(frame)

            frame=tracker.draw(frame,results)

            gestures=recognizer.recognize(results)

            mask = segmenter.segment(frame)

            if mask is not None:

                binary_mask = (mask > 0.5).astype(np.uint8) * 255

                cv2.imshow("Original", frame)
                cv2.imshow("Person Mask", binary_mask)
            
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
        segmenter.close()
        cv2.destroyAllWindows()


if __name__=="__main__":
    main()