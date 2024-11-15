import signal
import sys
import traceback
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import cv2
import numpy as np
import threading
import ArducamDepthCamera as ac

# Signal handler for graceful shutdown
def signal_handler(sig, frame):
    print('Closing application...')
    sys.exit(0)

# Class to process pose landmarks with proper synchronization
class PoseLandmarkerProcessor:
    def __init__(self):
        self.result = None
        self.output_image = None
        self.lock = threading.Lock()

    def process_result(self, result: vision.PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
        with self.lock:
            self.result = result
            self.output_image = output_image

# Function to draw landmarks on the image
def draw_landmarks_on_image(rgb_image, detection_result):
    pose_landmarks_list = detection_result.pose_landmarks
    annotated_image = np.copy(rgb_image)

    for pose_landmarks in pose_landmarks_list:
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
            solutions.drawing_styles.get_default_pose_landmarks_style()
        )
    return annotated_image

# Main function
def main():
    # Set up signal handling
    signal.signal(signal.SIGINT, signal_handler)
    cam = None
    try:
        cam = ac.ArducamCamera()

        if not cam.open(ac.TOFConnect.CSI, 0):
            print("Failed to open camera")
            return

        if not cam.start(ac.TOFOutput.DEPTH):
            print("Failed to start camera")
            return

        r = cam.getControl(ac.TOFControl.RANGE)
        if r <= 0:
            print("Invalid range value")
            return

        processor = PoseLandmarkerProcessor()
        frame_timestamp_ms = 0

        # Define Mediapipe task options
        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode
        model_path = './models/pose_landmarker_lite.task'

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.LIVE_STREAM,
            result_callback=processor.process_result
        )

        # Create the pose landmarker
        with PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                frame = None
                try:
                    frame = cam.requestFrame(200)

                    if frame is None:
                        continue

                    if not isinstance(frame, ac.DepthData):
                        continue

                    depth_buf = frame.getDepthData()
                    confidence_buf = frame.getConfidenceData()

                    if depth_buf is None or depth_buf.size == 0:
                        continue

                    # Process the depth buffer
                    result_image = (depth_buf * (255.0 / r)).astype(np.uint8)
                    rgb_frame = cv2.cvtColor(result_image, cv2.COLOR_GRAY2RGB)

                    if rgb_frame is None or rgb_frame.size == 0:
                        continue

                    # Create Mediapipe image
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    landmarker.detect_async(mp_image, int(frame_timestamp_ms))

                    frame_timestamp_ms += 200

                    # Process results with synchronization
                    with processor.lock:
                        if processor.result is not None:
                            result = processor.result
                            output_image = processor.output_image
                            processor.result = None

                            if output_image is not None:
                                annotated_image = draw_landmarks_on_image(
                                    output_image.numpy_view(), result
                                )
                                cv2.imshow("Annotated Image",
                                           cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))

                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                finally:
                    if frame is not None:
                        cam.releaseFrame(frame)

    except Exception as e:
        print(f"Error occurred: {e}")
        traceback.print_exc()

    finally:
        if cam is not None:
            try:
                cam.stop()
                cam.close()
            except Exception as e:
                print(f"Error closing camera: {e}")
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()