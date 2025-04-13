import ArducamDepthCamera as ac
import cv2
import numpy as np
import mediapipe as mp
import time

# --- Configuration ---
CAMERA_RANGE = 4.0 # Set camera range (e.g., 4.0 meters). Use float.
ROTATE_IMAGE = True # Set to True if your camera feed needs 180-degree rotation

# MediaPipe Pose Configuration
MODEL_COMPLEXITY = 1 # 0=light, 1=full, 2=heavy (higher accuracy, slower)
MIN_DETECTION_CONFIDENCE = 0.5 # Minimum confidence value ([0.0, 1.0]) for pose detection
MIN_TRACKING_CONFIDENCE = 0.5  # Minimum confidence value ([0.0, 1.0]) for pose tracking

# --- MediaPipe Setup ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# --- Main Application Class ---
class RealtimePoseEstimatorMediaPipe:
    def __init__(self):
        self.cam = ac.ArducamCamera()
        self.range = float(CAMERA_RANGE) # Ensure range is float
        # Initialize MediaPipe Pose
        self.pose = mp_pose.Pose(
            static_image_mode=False, # Process video stream
            model_complexity=MODEL_COMPLEXITY,
            smooth_landmarks=True,
            enable_segmentation=False, # Disable segmentation for potentially better speed
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE)
        print(f"MediaPipe Pose initialized with complexity={MODEL_COMPLEXITY}, "
              f"det_conf={MIN_DETECTION_CONFIDENCE}, track_conf={MIN_TRACKING_CONFIDENCE}")


    def setup_camera(self):
        print("Opening camera...")
        # Using Connection.TOF for Arducam ToF cameras is often correct
        ret = self.cam.open(ac.Connection.TOF)
        if not ret:
            # Fallback or specific type if TOF doesn't work
            print("Failed to open with Connection.TOF, trying CSI...")
            ret = self.cam.open(ac.Connection.CSI, 0)
            if not ret:
             raise RuntimeError("Failed to open camera with TOF or CSI connection.")

        # Attempt to set range. Note: Some ToF cameras might have fixed ranges
        # or specific control methods not covered by the generic setControl.
        try:
            self.cam.setControl(ac.Control.RANGE, int(self.range))
            # Verify the range if possible
            current_range_setting = self.cam.getControl(ac.Control.RANGE)
            print(f"Attempted to set camera range to {int(self.range)}m. Current setting: {current_range_setting}")
            # Update self.range based on actual setting if needed, ensure it's float
            self.range = float(current_range_setting) if current_range_setting > 0 else self.range

        except Exception as e:
            print(f"Warning: Could not set/get camera range via standard controls: {e}")
            print(f"Proceeding with assumed range: {self.range}m")


        ret = self.cam.start(ac.FrameType.DEPTH)
        if not ret:
            self.cam.close()
            raise RuntimeError("Failed to start camera depth stream")
        print("Camera started successfully.")


    def process_camera_frame(self, depth_buf):
        # 1. Normalize Depth: Convert depth data (often floats in meters) to 0-255 range
        # Clamp values to the effective range to avoid extreme highs/lows affecting normalization
        depth_buf_clamped = np.clip(depth_buf, 0.0, self.range)
        # Check if range is valid before division
        if self.range > 0:
            depth_normalized = (depth_buf_clamped / self.range) * 255.0
        else:
             # Handle zero range case (e.g., fallback normalization or default image)
             depth_normalized = depth_buf_clamped * (255.0 / 4.0) # Assume 4m range if actual is 0/invalid

        depth_normalized = depth_normalized.astype(np.uint8)

        # 2. Convert to BGR: Create a 3-channel image for visualization and MediaPipe input
        # MediaPipe expects RGB, but OpenCV drawing works best on BGR. We'll convert later.
        bgr_frame = cv2.cvtColor(depth_normalized, cv2.COLOR_GRAY2BGR)

        # 3. Rotate if needed
        if ROTATE_IMAGE:
            bgr_frame = cv2.rotate(bgr_frame, cv2.ROTATE_180)

        return bgr_frame

    def run(self):
        self.setup_camera()
        print("\nStarting real-time MediaPipe Pose estimation...")
        print("Press 'q' to quit.")

        prev_time = 0

        try:
            while True:
                # Request frame from camera
                frame_data = self.cam.requestFrame(200) # 200ms timeout
                if frame_data is None:
                    time.sleep(0.01) # Avoid busy-waiting
                    continue

                # Ensure it's depth data
                if not isinstance(frame_data, ac.DepthData):
                     self.cam.releaseFrame(frame_data)
                     continue

                # --- Get Depth Data ---
                # Assuming depth_data gives a NumPy array of depth values (e.g., in meters)
                depth_buf = frame_data.depth_data
                if depth_buf is None or depth_buf.size == 0:
                     print("Warning: Received empty depth buffer.")
                     self.cam.releaseFrame(frame_data)
                     continue

                # --- Process for Visualization & MediaPipe ---
                bgr_frame = self.process_camera_frame(depth_buf)
                if bgr_frame is None or bgr_frame.size == 0:
                    print("Warning: Processed frame is empty.")
                    self.cam.releaseFrame(frame_data)
                    continue

                # --- Prepare Frame for MediaPipe ---
                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                # To improve performance, optionally mark the image as not writeable to
                # pass by reference.
                rgb_frame.flags.writeable = False

                # --- Run MediaPipe Inference ---
                results = self.pose.process(rgb_frame)

                # --- Draw Landmarks ---
                # Make the frame writeable again for drawing
                rgb_frame.flags.writeable = True
                # We draw on the BGR frame because mp_drawing expects BGR order by default
                # (though it can be configured). Drawing on the original BGR avoids extra conversion.
                annotated_frame = bgr_frame.copy() # Draw on a copy
                if results.pose_landmarks:
                    mp_drawing.draw_landmarks(
                        image=annotated_frame,
                        landmark_list=results.pose_landmarks,
                        connections=mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())

                # --- Calculate and Display FPS ---
                curr_time = time.time()
                fps = 1 / (curr_time - prev_time)
                prev_time = curr_time
                cv2.putText(annotated_frame, f"FPS: {int(fps)}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)


                # --- Display ---
                cv2.imshow("Real-time ToF MediaPipe Pose Estimation", annotated_frame)

                # --- Cleanup and Key Handling ---
                self.cam.releaseFrame(frame_data)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Quitting...")
                    break

        except Exception as e:
            print(f"An error occurred during execution: {e}")
            import traceback
            traceback.print_exc() # Print detailed traceback
        finally:
            print("Stopping camera and cleaning up...")
            self.pose.close() # Release MediaPipe resources
            self.cam.stop()
            self.cam.close()
            cv2.destroyAllWindows()
            print("Cleanup complete.")

# --- Main Execution ---
if __name__ == "__main__":
    try:
        estimator = RealtimePoseEstimatorMediaPipe()
        estimator.run()
    except RuntimeError as e:
        print(f"Initialization failed: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()
