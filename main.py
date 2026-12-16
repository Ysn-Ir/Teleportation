import cv2 
from camera.camera_manager import CameraManager 


def main():
    camera=CameraManager()

    try:
        camera.start()

        while True:
            frame=camera.read()

            if frame is None :
                continue

            cv2.imshow("Camera",frame)

            if cv2.waitKey(1) & 0xFF==ord('q'):
                break

    finally:
        camera.release
        cv2.destroyAllWindows()


if __name__=="__main__":
    main()