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

def main():
    cam = ArducamTOFCamera()
    processor = PoseProcessor()  # Assuming this exists
    
    # Initialize camera with explicit settings
    cam.start()
    time.sleep(2)  # Warm-up time
    
    try:
        while True:
            # Add frame rate control
            start_time = time.time()
            
            # Capture frame with error checking
            frame = cam.get_frame()
            if frame is None:
                print("Failed to grab frame")
                continue
                
            # Ensure frame is valid
            if frame.size == 0:
                print("Empty frame detected")
                continue

            # Process frame
            processor.process_frame(frame)

            if processor.result is not None:
                with processor.lock:
                    result = processor.result
                    output_image = processor.output_image
                    processor.result = None

                if result and output_image is not None:
                    annotated_image = draw_landmarks_on_image(output_image.numpy_view(), result)
                    cv2.imshow("Annotated Image", cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
                    
                    if result.segmentation_masks:
                        segmentation_mask = result.segmentation_masks[0].numpy_view()
                        visualized_mask = np.repeat(segmentation_mask[:, :, np.newaxis], 3, axis=2) * 255
                        cv2.imshow("Segmentation Mask", visualized_mask.astype(np.uint8))

            # Control frame rate (e.g., 30 FPS)
            elapsed_time = time.time() - start_time
            if elapsed_time < 1/30:  # 30 FPS
                time.sleep(1/30 - elapsed_time)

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
