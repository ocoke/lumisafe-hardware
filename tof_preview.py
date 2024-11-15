import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import cv2
import numpy as np
import time
import threading
import ArducamDepthCamera as ac

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarkerResult = mp.tasks.vision.PoseLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
mp_drawing = mp.solutions.drawing_utils 
mp_drawing_styles = mp.solutions.drawing_styles

model_path = './models/pose_landmarker_lite.task'

confidence_value = 30

def getPreviewRGB(preview: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    preview = np.nan_to_num(preview)
    preview[confidence < confidence_value] = (0, 0, 0)
    return preview

def draw_landmarks_on_image(rgb_image, detection_result):
    pose_landmarks_list = detection_result.pose_landmarks
    annotated_image = np.copy(rgb_image)

    # Loop through the detected poses to visualize.
    for idx in range(len(pose_landmarks_list)):
        pose_landmarks = pose_landmarks_list[idx]

        # Draw the pose landmarks.
        pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        pose_landmarks_proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(
                x=landmark.x, y=landmark.y, z=landmark.z
            ) for landmark in pose_landmarks
        ])
        solutions.drawing_utils.draw_landmarks(
            annotated_image,
            pose_landmarks_proto,
            solutions.pose.POSE_CONNECTIONS,
            solutions.drawing_styles.get_default_pose_landmarks_style())
    return annotated_image

class PoseLandmarkerProcessor:
    def __init__(self):
        self.result = None
        self.output_image = None
        self.lock = threading.Lock()

    def process_result(self, result: PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
        with self.lock:
            self.result = result
            self.output_image = output_image

# Key changes to fix segmentation faults
def main():
    cam = ac.ArducamCamera()
    
    if not cam.open(ac.TOFConnect.CSI, 0):
        print("Failed to open camera")
        return
        
    if not cam.start(ac.TOFOutput.DEPTH):
        print("Failed to start camera")
        cam.close()
        return

    r = cam.getControl(ac.TOFControl.RANGE)
    if r <= 0:
        print("Invalid range value")
        cam.close()
        return

    processor = PoseLandmarkerProcessor()
    frame_timestamp_ms = 0

    try:
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.LIVE_STREAM,
            result_callback=processor.process_result)
        
        with PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                # Add timeout to prevent infinite blocking
                frame = cam.requestFrame(200)
                
                if frame is None:
                    continue
                    
                if not isinstance(frame, ac.DepthData):
                    cam.releaseFrame(frame)
                    continue

                try:
                    depth_buf = frame.getDepthData()
                    confidence_buf = frame.getConfidenceData()
                    
                    if depth_buf is None or confidence_buf is None:
                        continue
                        
                    result_image = (depth_buf * (255.0 / r)).astype(np.uint8)
                    rgb_frame = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
                    
                    # Ensure valid image data
                    if rgb_frame.size == 0:
                        continue
                        
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    landmarker.detect_async(mp_image, int(frame_timestamp_ms))
                    
                finally:
                    # Always release frame
                    cam.releaseFrame(frame)
                
                frame_timestamp_ms += 200

                # Process results with proper synchronization
                with processor.lock:
                    if processor.result is not None:
                        result = processor.result
                        output_image = processor.output_image
                        processor.result = None

                        if output_image is not None:
                            annotated_image = draw_landmarks_on_image(
                                output_image.numpy_view(), result)
                            cv2.imshow("Annotated Image", 
                                     cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))

                key = cv2.waitKey(1)
                if key == ord('q'):
                    break
                    
    except Exception as e:
        print(f"Error occurred: {e}")
        
    finally:
        cam.stop()
        cam.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
if __name__ == "__main__":
    main()
