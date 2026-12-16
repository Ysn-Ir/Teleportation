import cv2 
import mediapipe as mp

from mediapipe.tasks import python

from mediapipe.tasks.python import vision


class HandTrack:

    def __init__(self,model_path='models/hand_landmarker.task'):
        base_options=python.BaseOptions(model_assest_path=model_path)

        options=vision.HandLandMarkerOptions(best_options=base_options,
                                             running_mode=vision.RunningMode.Video,
                                             num_hands=2,
                                             min_hand_detection_confidence=0.5,
                                             min_hand_presence_confidence=0.5,
                                             min_tracking_confidence=0.5                                       
                                             )
        self.detector=vision.HandLandmarker.create_from_options(options)
        self.timestamp=0

    def detect(self,frame):
        rgb_frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        mp_image=mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=rgb_frame)
        self.timestamp+=1

        results=self.detector.detect_for_video(mp_image,self.timestamp*33)

        return results

    def draw(self,frame,results):
        if not results.hand_landmarks:
            return frame
        height , width ,_ =frame.shape
        for hand_landmarks in results.hand_landmarks:
            points=[]
            for landmark in hand_landmarks:
                x=int( landmark.x*width)
                y=int( landmark.y*height)

                points.append((x,y))

                cv2.circle(frame,(x,y),4,(0,255,0),-1)


             #connections

            for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS:
                start=points[conn.start]
                end=points[conn.end]

                cv2.line(frame,start,end,(255,0,0),2)
        return frame

    def close(self):
        self.detector.close()