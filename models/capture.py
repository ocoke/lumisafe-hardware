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

def resize_to_4_3_ratio(image, target_width=720):
    # Calculate target height for 4:3 ratio
    target_height = int(target_width * 3 / 4)
    return cv2.resize(image, (target_width, target_height))

def draw_landmarks_on_image(rgb_image, detection_result):
    pose_landmarks_list = detection_result.pose_landmarks
    annotated_image = np.copy(rgb_image)

    for idx in range(len(pose_landmarks_list)):
        pose_landmarks = pose_landmarks_list[idx]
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
        self.processing = False

    def process_result(self, result: PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
        with self.lock:
            self.result = result
            self.output_image = output_image
            self.processing = False

def main():
    # Initialize cameras
    tof_cam = ac.ArducamCamera()
    webcam = cv2.VideoCapture(0)
    
    # Set webcam resolution to 4:3 ratio
    webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 720)
    webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    # Initialize ToF camera
    ret = tof_cam.open(ac.TOFConnect.CSI, 0)
    if not ret:
        print("Failed to open ToF camera")
        return
    
    ret = tof_cam.start(ac.TOFOutput.DEPTH)
    if not ret:
        print("Failed to start ToF camera")
        return

    r = tof_cam.getControl(ac.TOFControl.RANGE)

    # Initialize MediaPipe processor
    processor = PoseLandmarkerProcessor()
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.LIVE_STREAM,
        result_callback=processor.process_result)

    with PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            # Capture webcam frame
            ret_webcam, webcam_frame = webcam.read()
            if not ret_webcam:
                print("Failed to capture webcam frame")
                break

            # Resize webcam frame to 4:3 ratio
            webcam_frame = resize_to_4_3_ratio(webcam_frame)

            # Process webcam frame with MediaPipe
            rgb_frame = cv2.cvtColor(webcam_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Capture ToF frame
            while True:
                old_frame = tof_cam.requestFrame(0)
                if old_frame is None:
                    break
                tof_cam.releaseFrame(old_frame)

            tof_frame = tof_cam.requestFrame(200)
            if tof_frame is not None and isinstance(tof_frame, ac.DepthData):
                # Process ToF frame
                depth_buf = tof_frame.getDepthData()
                tof_result_image = (depth_buf * (255.0 / r)).astype(np.uint8)
                tof_rgb_frame = cv2.cvtColor(tof_result_image, cv2.COLOR_GRAY2RGB)
                tof_rgb_frame = cv2.rotate(tof_rgb_frame, cv2.ROTATE_180)
                # Resize ToF frame to 4:3 ratio
                # tof_rgb_frame = resize_to_4_3_ratio(tof_rgb_frame)
                tof_cam.releaseFrame(tof_frame)

            # Process frame with MediaPipe if not currently processing
            if not processor.processing:
                processor.processing = True
                frame_timestamp_ms = int(time.time() * 1000)
                landmarker.detect_async(mp_image, frame_timestamp_ms)

            # Display results if available
            if processor.result is not None:
                with processor.lock:
                    result = processor.result
                    output_image = processor.output_image
                    processor.result = None

                # Draw landmarks on both webcam and ToF frames
                annotated_webcam = draw_landmarks_on_image(output_image.numpy_view(), result)
                annotated_tof = draw_landmarks_on_image(tof_rgb_frame, result)

                # Display both frames
                cv2.imshow("Webcam with Pose Detection", 
                          cv2.cvtColor(annotated_webcam, cv2.COLOR_RGB2BGR))
                cv2.imshow("ToF Camera with Pose Detection", 
                          cv2.cvtColor(annotated_tof, cv2.COLOR_RGB2BGR))

            # Check for quit command
            key = cv2.waitKey(1)
            if key == ord('q'):
                break

    # Cleanup
    tof_cam.stop()
    tof_cam.close()
    webcam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()