import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import cv2
import numpy as np
import ArducamDepthCamera as ac
import time, random




BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarkerResult = mp.tasks.vision.PoseLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode
mp_drawing = mp.solutions.drawing_utils 
mp_drawing_styles = mp.solutions.drawing_styles

model_path = '/home/junyu/lumisafe-hardware/pose_landmarker_lite.task'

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

# Create a pose landmarker instance with the live stream mode:
def process_result(result: PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    print('pose landmarker result: {}'.format(result))
    annotated_image = draw_landmarks_on_image(output_image.numpy_view(), result)
    cv2.imshow("Mediapipe Output", cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
    segmentation_mask = result.segmentation_masks[0].numpy_view()
    visualized_mask = np.repeat(segmentation_mask[:,:,np.newaxis], 3, axis=2) * 255
    cv2.imshow("Mediapipe Output", visualized_mask)
    # cv2.imshow(output_image)


options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=process_result)


def main():
    cap=cv2.VideoCapture("main.mp4")
    with PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            success, frame = cap.read()
            if success:
                cv2.imshow("Raw Frame", frame)
                frame = cv2.resize(frame, (1280, 720))
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                landmarker.detect_async(mp_image, int(time.time() * 1000))
        

            key = cv2.waitKey(1)
            if key == ord('q'):
                break
        cap.release()

main()

