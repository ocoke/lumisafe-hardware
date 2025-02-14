import argparse
import sys
import time
import json
from datetime import datetime
import os

import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2

import lgpio  # <-- Use rpi-lgpio

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Global variables to calculate FPS
COUNTER, FPS = 0, 0
START_TIME = time.time()
DETECTION_RESULT = None

# Global variables for RGB uploads
last_uploaded_rgb_path = None
last_uploaded_rgb_mtime = 0

# ----- GPIO SETUP (rpi-lgpio) -----
CHIP = 0           # This typically corresponds to /dev/gpiochip0
OUTPUT_PIN = 18    # BCM pin 18 (physical pin 12 on Raspberry Pi)
h = lgpio.gpiochip_open(CHIP)
# Claim OUTPUT_PIN as output, initial LOW
lgpio.gpio_claim_output(h, OUTPUT_PIN, 0)

# We'll pulse once per second if a pose is detected
last_trigger_time = 0.0
trigger_interval = 1.0  # 1 second

def run(model: str, num_poses: int,
        min_pose_detection_confidence: float,
        min_pose_presence_confidence: float, min_tracking_confidence: float,
        output_segmentation_masks: bool,
        camera_id: int, width: int, height: int) -> None:
    """Continuously run inference on images acquired from the camera,
       and pulse a GPIO line once per second if a person is detected.
    """

    # Start capturing video input from the camera
    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    # Create directories for annotation and image storage
    os.makedirs("training_data/annotations", exist_ok=True)
    os.makedirs("training_data/rgb_images", exist_ok=True)

    # Visualization parameters
    row_size = 50  # pixels
    left_margin = 24  # pixels
    text_color = (0, 0, 0)  # black
    font_size = 1
    font_thickness = 1
    fps_avg_frame_count = 10
    overlay_alpha = 0.5
    mask_color = (100, 100, 0)  # cyan

    def save_result(result: vision.PoseLandmarkerResult,
                    unused_output_image: mp.Image, timestamp_ms: int):
        global FPS, COUNTER, START_TIME, DETECTION_RESULT
        if COUNTER % fps_avg_frame_count == 0:
            FPS = fps_avg_frame_count / (time.time() - START_TIME)
            START_TIME = time.time()

        DETECTION_RESULT = result
        COUNTER += 1

    # Initialize the pose landmarker model
    base_options = python.BaseOptions(model_asset_path="./pose_landmarker_lite.task")
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_poses=num_poses,
        min_pose_detection_confidence=min_pose_detection_confidence,
        min_pose_presence_confidence=min_pose_presence_confidence,
        min_tracking_confidence=min_tracking_confidence,
        output_segmentation_masks=output_segmentation_masks,
        result_callback=save_result)
    detector = vision.PoseLandmarker.create_from_options(options)

    global last_trigger_time  # We’ll update inside loop

    # Continuously capture images from the camera and run inference
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            sys.exit('ERROR: Unable to read from webcam. Check camera settings.')

        image = cv2.flip(image, 1)
        # Crop image to center with a 4:3 ratio
        h_img, w_img = image.shape[:2]
        target_ratio = 4/3
        current_ratio = w_img / h_img
        if current_ratio > target_ratio:
            new_width = int(h_img * target_ratio)
            x_offset = (w_img - new_width) // 2
            image = image[:, x_offset:x_offset+new_width]
        elif current_ratio < target_ratio:
            new_height = int(w_img / target_ratio)
            y_offset = (h_img - new_height) // 2
            image = image[y_offset:y_offset+new_height, :]
        # Convert the image from BGR to RGB as required by the TFLite model.
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        # Run pose landmarker using the model.
        detector.detect_async(mp_image, time.time_ns() // 1_000_000)

        # Show the FPS
        fps_text = f'FPS = {FPS:.1f}'
        cv2.putText(image, fps_text, (left_margin, row_size),
                    cv2.FONT_HERSHEY_DUPLEX,
                    font_size, text_color, font_thickness, cv2.LINE_AA)

        # If any pose is detected, we can pulse once per second
        if DETECTION_RESULT:
            # Check if there's at least one pose
            if DETECTION_RESULT.pose_landmarks:
                current_time = time.time()
                if current_time - last_trigger_time >= trigger_interval:
                    # Pulse the GPIO
                    lgpio.gpio_write(h, OUTPUT_PIN, 1)  # Set HIGH
                    time.sleep(0.05)  # short pulse of 50ms
                    lgpio.gpio_write(h, OUTPUT_PIN, 0)  # Set LOW
                    last_trigger_time = current_time

                    # Draw landmarks
                    for pose_landmarks in DETECTION_RESULT.pose_landmarks:
                        pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
                        pose_landmarks_proto.landmark.extend([
                            landmark_pb2.NormalizedLandmark(x=landmark.x, y=landmark.y, z=landmark.z)
                            for landmark in pose_landmarks
                        ])
                        mp_drawing.draw_landmarks(
                            image,
                            pose_landmarks_proto,
                            mp_pose.POSE_CONNECTIONS,
                            mp_drawing_styles.get_default_pose_landmarks_style())

                    # ----- SAVE ANNOTATION & IMAGE -----
                    # Generate timestamp-based filename
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    image_filename = f"frame_{timestamp}.png"
                    annotation_filename = f"frame_{timestamp}.json"
                    image_path = os.path.join("training_data/rgb_images", image_filename)
                    annotation_path = os.path.join("training_data/annotations", annotation_filename)
                    
                    # Save the RGB image (with drawn landmarks)
                    cv2.imwrite(image_path, image)
                    
                    # Convert pose landmarks to a JSON-serializable dict
                    annotation = {"pose_landmarks": []}
                    for pose in DETECTION_RESULT.pose_landmarks:
                        landmarks = []
                        for lm in pose:
                            landmarks.append({"x": lm.x, "y": lm.y, "z": lm.z})
                        annotation["pose_landmarks"].append(landmarks)
                    with open(annotation_path, "w") as f:
                        json.dump(annotation, f)
                    
                    # Upload image if new (600 seconds interval) using uploader.upload_image
                    from training.uploader import upload_image
                    global last_uploaded_rgb_path, last_uploaded_rgb_mtime
                    mtime = os.path.getmtime(image_path)
                    if (last_uploaded_rgb_path != image_path and 
                            mtime > last_uploaded_rgb_mtime + 600):
                        print(f"New RGB image found: {image_path}")
                        upload_image(image_path, "/upload_rgb")
                        last_uploaded_rgb_path = image_path
                        last_uploaded_rgb_mtime = mtime
                    else:
                        print("No new RGB image to upload.")
                    # ---------------------------------

        # (Optional) Overlay segmentation masks
        if output_segmentation_masks and DETECTION_RESULT:
            if DETECTION_RESULT.segmentation_masks is not None:
                segmentation_mask = DETECTION_RESULT.segmentation_masks[0].numpy_view()
                mask_image = np.zeros(image.shape, dtype=np.uint8)
                mask_image[:] = mask_color
                condition = np.stack((segmentation_mask,) * 3, axis=-1) > 0.1
                visualized_mask = np.where(condition, mask_image, image)
                image = cv2.addWeighted(image, overlay_alpha, visualized_mask, overlay_alpha, 0)

        cv2.imshow('pose_landmarker', image)

        # Stop the program if the ESC key is pressed.
        if cv2.waitKey(1) & 0xFF == 27:
            break

    detector.close()
    cap.release()
    cv2.destroyAllWindows()
    lgpio.gpiochip_close(h)  # Cleanup GPIO

def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--model',
                        help='Name of the pose landmarker model bundle.',
                        required=False,
                        default='pose_landmarker.task')
    parser.add_argument('--numPoses',
                        help='Max number of poses that can be detected.',
                        required=False,
                        default=1)
    parser.add_argument('--minPoseDetectionConfidence',
                        help='Minimum confidence for detection.',
                        required=False,
                        default=0.5)
    parser.add_argument('--minPosePresenceConfidence',
                        help='Minimum confidence for presence score.',
                        required=False,
                        default=0.5)
    parser.add_argument('--minTrackingConfidence',
                        help='Minimum confidence score for tracking.',
                        required=False,
                        default=0.5)
    parser.add_argument('--outputSegmentationMasks',
                        help='Visualize segmentation mask.',
                        required=False,
                        action='store_true')
    parser.add_argument('--cameraId', help='Camera id.', required=False, default=0)
    parser.add_argument('--frameWidth',
                        help='Frame width.', required=False, default=1280)
    parser.add_argument('--frameHeight',
                        help='Frame height.', required=False, default=960)
    args = parser.parse_args()

    run(args.model,
        int(args.numPoses),
        float(args.minPoseDetectionConfidence),
        float(args.minPosePresenceConfidence),
        float(args.minTrackingConfidence),
        args.outputSegmentationMasks,
        int(args.cameraId),
        int(args.frameWidth),
        int(args.frameHeight))

if __name__ == '__main__':
    main()
