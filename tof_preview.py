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
        self.processing = False  # Flag to indicate if processing is ongoing

    def process_result(self, result: PoseLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
        with self.lock:
            self.result = result
            self.output_image = output_image
            self.processing = False  # Reset the flag when processing is done


def calc_depth_mean(point_x, point_y, depth_buf):
    if point_x >= 179 or point_x <= 0 or point_y >= 179 or point_y <= 0:
        return
    d = 10
    points = [
        depth_buf[point_x - d][point_y - d], depth_buf[point_x][point_y - d], depth_buf[point_x + d][point_y - d],
        depth_buf[point_x - d][point_y ], depth_buf[point_x][point_y], depth_buf[point_x + d][point_y],
        depth_buf[point_x - d][point_y + d], depth_buf[point_x][point_y + d], depth_buf[point_x + d][point_y + d]
    ]

    return sum(points)/9

def main():
    cam = ac.ArducamCamera()
    cfg_path = None
    black_color = (0, 0, 0)
    white_color = (255, 255, 255)
    ret = cam.open(ac.TOFConnect.CSI, 0)

    ret = cam.start(ac.TOFOutput.DEPTH)

    r = cam.getControl(ac.TOFControl.RANGE)

    processor = PoseLandmarkerProcessor()
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.LIVE_STREAM,
        result_callback=processor.process_result)

    # log = 0
    with PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            # Discard any frames currently in the buffer
            while True:
                old_frame = cam.requestFrame(0)
                if old_frame is None:
                    break
                cam.releaseFrame(old_frame)

            frame = cam.requestFrame(200)

            if frame is None or not isinstance(frame, ac.DepthData):
                continue

            depth_buf = frame.getDepthData()
            # if log % 30 == 0:
            #     # print([
                    
            #     # ])
            #     print([calc_depth_mean(30, 30, depth_buf), calc_depth_mean(90, 30, depth_buf), calc_depth_mean(150, 30, depth_buf),])
            #     print([calc_depth_mean(30, 90, depth_buf), calc_depth_mean(90, 90, depth_buf), calc_depth_mean(150, 90, depth_buf),])
            #     print([calc_depth_mean(30, 150, depth_buf), calc_depth_mean(90, 150, depth_buf), calc_depth_mean(150, 150, depth_buf),])
            #     print("-----")
            #     # log = False
            #     log += 1
            # else:
            #     log += 1
            confidence_buf = frame.getConfidenceData()

            result_image = (depth_buf * (255.0 / r)).astype(np.uint8)
            # rgb_frame = result_image
            rgb_frame = cv2.cvtColor(result_image, cv2.COLOR_GRAY2RGB)
            # rgb_frame = cv2.applyColorMap(rgb_frame, cv2.COLORMAP_RAINBOW)
            rotated_frame = cv2.rotate(rgb_frame, cv2.ROTATE_180)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rotated_frame)

            # Only process a new frame if the previous one has been processed
            if not processor.processing:
                processor.processing = True  # Set the flag to indicate processing has started
                frame_timestamp_ms = int(time.time() * 1000)  # Use current timestamp
                landmarker.detect_async(mp_image, frame_timestamp_ms)

            cam.releaseFrame(frame)

            # Display the results if available
            if processor.result is not None:
                with processor.lock:
                    result = processor.result
                    output_image = processor.output_image
                    processor.result = None  # Reset to indicate we've processed this result

                annotated_image = draw_landmarks_on_image(output_image.numpy_view(), result)
                cv2.imshow("Annotated Image", cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))

                if result.segmentation_masks:
                    segmentation_mask = result.segmentation_masks[0].numpy_view()
                    visualized_mask = np.repeat(segmentation_mask[:, :, np.newaxis], 3, axis=2) * 255
                    cv2.imshow("Segmentation Mask", visualized_mask.astype(np.uint8))

            key = cv2.waitKey(1)
            if key == ord('q'):
                break

    cam.stop()
    cam.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()