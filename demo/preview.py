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
        self.range = float(CAMERA_RANGE) # Ensure range is float (in meters)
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
        # Using Connection.CSI as per the working example.
        # The '0' is typically the camera index or a device identifier.
        ret_open = self.cam.open(ac.Connection.CSI, 0) 
        
        # Arducam SDK: 0 means success, non-zero is an error code.
        if ret_open != 0: 
            raise RuntimeError(f"Failed to open camera with CSI connection (error code: {ret_open}).")
        print("Successfully opened camera with Connection.CSI.")

        # --- Attempt to set and verify camera range ---
        # self.range is currently in meters (e.g., 4.0 from CAMERA_RANGE)
        # Arducam SDK's RANGE control likely expects millimeters.
        try:
            desired_range_mm = int(self.range * 1000) 
            self.cam.setControl(ac.Control.RANGE, desired_range_mm)
            
            # Verify the range. Assume getControl returns the value in the same unit it was set (mm).
            current_range_setting_mm = self.cam.getControl(ac.Control.RANGE)
            print(f"Attempted to set camera range to {desired_range_mm}mm. Current SDK setting: {current_range_setting_mm}mm")
            
            # Update self.range (which must be in meters for processing)
            # based on actual SDK setting (assumed to be in mm).
            if current_range_setting_mm > 0:
                self.range = float(current_range_setting_mm / 1000.0)
            # If setting failed or returned 0, self.range keeps its initial value from CAMERA_RANGE.
            print(f"Using camera range for depth processing: {self.range}m")

        except Exception as e:
            # This exception might occur if ac.Control.RANGE is not available for the specific camera,
            # or if setControl/getControl fails for other reasons.
            print(f"Warning: Could not set/get camera range via standard controls: {e}")
            print(f"Proceeding with assumed range: {self.range}m (from CAMERA_RANGE). Ensure this matches camera's actual capabilities.")

        # --- Start camera depth stream ---
        # cam.start() also typically returns 0 for success, non-zero for error.
        ret_start = self.cam.start(ac.FrameType.DEPTH)
        if ret_start != 0:
            self.cam.close() # Ensure camera is closed if starting the stream fails after a successful open
            raise RuntimeError(f"Failed to start camera depth stream (error code: {ret_start})")
        
        print("Camera started successfully.")

    def process_camera_frame(self, depth_buf):
        # 1. Normalize Depth: Convert depth data to 0-255 range
        # depth_buf is assumed to be in meters from the Arducam SDK for ToF cameras.
        # self.range is in meters.
        
        # Clamp values to the effective range (0 to self.range meters)
        depth_buf_clamped = np.clip(depth_buf, 0.0, self.range)
        
        # Normalize to 0-255
        if self.range > 0:
            depth_normalized = (depth_buf_clamped / self.range) * 255.0
        else:
            # Fallback if range is zero (should not happen with proper setup)
            # Assuming a default range (e.g., 4m) for normalization to prevent division by zero
            print("Warning: Camera range is zero. Using default 4.0m for depth normalization.")
            depth_normalized = (depth_buf_clamped / 4.0) * 255.0 

        depth_normalized = depth_normalized.astype(np.uint8)

        # 2. Convert to BGR: Create a 3-channel image for visualization and MediaPipe input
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
                # depth_data from Arducam ToF is typically a NumPy array of depth values in meters.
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
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                rgb_frame.flags.writeable = False # Performance optimization

                # --- Run MediaPipe Inference ---
                results = self.pose.process(rgb_frame)

                # --- Draw Landmarks ---
                rgb_frame.flags.writeable = True # Make writeable for drawing
                # We draw on the BGR frame as mp_drawing often defaults to BGR.
                annotated_frame = bgr_frame.copy() 
                if results.pose_landmarks:
                    mp_drawing.draw_landmarks(
                        image=annotated_frame,
                        landmark_list=results.pose_landmarks,
                        connections=mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())

                # --- Calculate and Display FPS ---
                curr_time = time.time()
                if prev_time > 0: # Avoid division by zero on first frame
                    fps = 1 / (curr_time - prev_time)
                    cv2.putText(annotated_frame, f"FPS: {int(fps)}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                prev_time = curr_time
                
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
            if hasattr(self, 'pose') and self.pose:
                self.pose.close() # Release MediaPipe resources
            if hasattr(self, 'cam'):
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
        print(f"Initialization or runtime failed: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()
