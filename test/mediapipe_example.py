import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import cv2
import numpy as np
import ArducamDepthCamera as ac
import time
import threading

confidence_value = 30
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarkerResult = mp.tasks.vision.PoseLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

model_path = '../models/pose_landmarker_lite.task'


def draw_landmarks_on_image(rgb_image, detection_result):
  pose_landmarks_list = detection_result.pose_landmarks
  annotated_image = np.copy(rgb_image)

  # Loop through the detected poses to visualize.
  for idx in range(len(pose_landmarks_list)):
    pose_landmarks = pose_landmarks_list[idx]

    # Draw the pose landmarks.
    pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
    pose_landmarks_proto.landmark.extend([
      landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z) for landmark in pose_landmarks
    ])
    solutions.drawing_utils.draw_landmarks(
      annotated_image,
      pose_landmarks_proto,
      solutions.pose.POSE_CONNECTIONS,
      solutions.drawing_styles.get_default_pose_landmarks_style())
  return annotated_image
  

def getPreviewRGB(preview: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    mask = confidence < confidence_value
    preview[mask] = 0
    return preview

def main():
    cam = ac.ArducamCamera()
    ret = cam.open(ac.TOFConnect.CSI, 0)
    ret = cam.start(ac.TOFOutput.DEPTH)
    r = cam.getControl(ac.TOFControl.RANGE)

    # Define the processing flag
    is_processing = threading.Event()
    is_processing.clear()

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.LIVE_STREAM,
        result_callback=process_result
    )

    with PoseLandmarker.create_from_options(options) as landmarker:
        start_time = time.time()
        desired_fps = 15  # Adjust as needed
        frame_duration = 1.0 / desired_fps

        while True:
            loop_start_time = time.time()
            frame = cam.requestFrame(2000)
            if frame is not None and isinstance(frame, ac.DepthData):
                depth_buf = frame.getDepthData()
                confidence_buf = frame.getConfidenceData()

                # Process depth buffer
                result_image = (depth_buf * (255.0 / r)).astype(np.uint8)
                result_image = cv2.applyColorMap(result_image, cv2.COLORMAP_RAINBOW)
                result_image = getPreviewRGB(result_image, confidence_buf)

                # Optionally resize the image
                # result_image = cv2.resize(result_image, (320, 240))

                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=result_image)
                timestamp_ms = int((time.time() - start_time) * 1000)

                if not is_processing.is_set():
                    is_processing.set()
                    landmarker.detect_async(mp_image, timestamp_ms)
                else:
                    print("Skipping frame, still processing the previous one.")

                cam.releaseFrame(frame)

                # Limit the frame rate
                elapsed_time = time.time() - loop_start_time
                if elapsed_time < frame_duration:
                    time.sleep(frame_duration - elapsed_time)

            else:
                print("Failed to retrieve frame")
                time.sleep(0.01)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cam.stop()
        cam.close()
        cv2.destroyAllWindows()

def process_result(result: PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global is_processing
    # Process the result
    print(f"Detected {len(result.pose_landmarks)} poses.")
    # Optionally, display the annotated image
    annotated_image = draw_landmarks_on_image(output_image.numpy_view(), result)
    cv2.imshow("Pose Landmarker", cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
    # Clear the flag to indicate processing is done
    is_processing.clear()

if __name__ == "__main__":
    main()
