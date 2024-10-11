import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import numpy as np
import ArducamDepthCamera as ac
import time

confidence_value = 30
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarkerResult = mp.tasks.vision.PoseLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
mp_drawing = mp.solutions.drawing_utils 
mp_drawing_styles = mp.solutions.drawing_styles

model_path = './pose_landmarker_lite.task'


# Create a pose landmarker instance with the live stream mode:
def print_result(result: PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    print('pose landmarker result: {}'.format(result))

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=print_result)

def getPreviewRGB(preview: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    preview = np.nan_to_num(preview)
    preview[confidence < confidence_value] = (0, 0, 0)
    return preview

def main():
    cam = ac.ArducamCamera()
    cfg_path = None
    black_color = (0,0,0)
    white_color = (255,255,255)
    ret = cam.open(ac.TOFConnect.CSI, 0)

    ret = cam.start(ac.TOFOutput.DEPTH)

    r = cam.getControl(ac.TOFControl.RANGE)

    with PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            frame = cam.requestFrame(2000)
            if frame is not None and isinstance(frame, ac.DepthData):
                depth_buf = frame.getDepthData()
                confidence_buf = frame.getConfidenceData()

                result_image = (depth_buf * (255.0 / r)).astype(np.uint8)
                result_image = cv2.applyColorMap(result_image, cv2.COLORMAP_RAINBOW)
                result_image = getPreviewRGB(result_image, confidence_buf)

                cv2.normalize(confidence_buf, confidence_buf, 1, 0, cv2.NORM_MINMAX)

                cv2.imshow("Preview", confidence_buf)

                cv2.imshow("Preview", result_image)

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=result_image)

                landmarker.detect_async(mp_image, int(time.time() * 1000))
            
                cam.releaseFrame(frame)

            key = cv2.waitKey(1)
            if key == ord('q'):
                break
        cam.stop()
        cam.close()

main()
