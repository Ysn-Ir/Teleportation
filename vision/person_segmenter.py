import cv2
import mediapipe as mp 

from mediapipe.tasks import python
from mediapipe.tasks.pytohn import vision

class PersonSegmenter:

    def __init__(self,model_path="models/self_segmenter.tfile"):
        base_options=python.BaseOptions(model_asset_path=model_path)

        options=vision.ImageSegmenter.create_from_options(base_options=base_options,
                                                          running_mode=vision.RunningMode.VIDEO,
                                                        output_confidence_masks=True)


        self.segmenter=vision.ImageSegmenter.create_from_options(options)

        self.timestamp=0

    def segment(self,frame):
        rgb_frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

        mp_image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb_frame)

        self.timestamp+=1

        results=self.segmenter.segment_for_video(mp_image,self.timestamp*33)

        if not results:
            return None

        mask=results.confidence_masks[0].numpy_view()

        return cv2.resize(mask,(frame.shape[1],frame.shape[0]))

    def close(self):
        self.segmenter.close()