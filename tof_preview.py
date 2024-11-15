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
import queue
import ArducamDepthCamera as ac

# Signal handler for graceful shutdown
def signal_handler(sig, frame):
    print('Closing application...')
    sys.exit(0)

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

def main():
    signal.signal(signal.SIGINT, signal_handler)
    try:
        cam = ac.ArducamCamera()
        if not cam.open(ac.TOFConnect.CSI, 0):
            print("Failed to open camera")
            return

        # Try capturing and displaying a frame without threading
        frame = cam.requestFrame(200)
        if frame:
            depth_buf = frame.getDepthData()
            result_image = (depth_buf * (255.0 / r)).astype(np.uint8)
            rgb_frame = cv2.cvtColor(result_image, cv2.COLOR_GRAY2RGB)
            cv2.imshow("Single Frame Test", rgb_frame)
            cv2.waitKey(0)
        cam.releaseFrame(frame)
        
    except Exception as e:
        print(f"Error occurred: {e}")
    finally:
        cam.stop()
        cam.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()