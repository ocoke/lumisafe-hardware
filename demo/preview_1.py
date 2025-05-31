import ArducamDepthCamera as ac
import cv2
import numpy as np
import mediapipe as mp
import time

# --- Configuration ---
# CAMERA_RANGE is now in MILLIMETERS. E.g., 4000 for 4 meters.
CAMERA_RANGE = 4000.0 # Set camera range (e.g., 4000.0 for 4 meters). Use float.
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
        # self.range will store the range in MILLIMETERS
        self.range = float(CAMERA_RANGE) 
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=MODEL_COMPLEXITY,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE)
        print(f"MediaPipe Pose initialized with complexity={MODEL_COMPLEXITY}, "
              f"det_conf={MIN_DETECTION_CONFIDENCE}, track_conf={MIN_TRACKING_CONFIDENCE}")

    def setup_camera(self):
        print("Opening camera...")
        ret_open = self.cam.open(ac.Connection.CSI, 0) 
        
        if ret_open != 0: 
            raise RuntimeError(f"Failed to open camera with CSI connection (error code: {ret_open}).")
        print("Successfully opened camera with Connection.CSI.")

        try:
            # self.range is in millimeters. Assume ac.Control.RANGE expects millimeters.
            desired_range_mm = int(self.range) 
            self.cam.setControl(ac.Control.RANGE, desired_range_mm)
            
            current_range_setting_mm = self.cam.getControl(ac.Control.RANGE)
            print(f"Attempted to set camera range to {desired_range_mm}mm. Current SDK setting: {current_range_setting_mm}mm")
            
            # Update self.range (in mm) based on actual SDK setting (assumed mm).
            if current_range_setting_mm > 0:
                self.range = float(current_range_setting_mm)
            print(f"Using camera range for depth processing: {self.range}mm")

        except Exception as e:
            print(f"Warning: Could not set/get camera range via standard controls: {e}")
            print(f"Proceeding with assumed range: {self.range}mm (from CAMERA_RANGE).")

        ret_start = self.cam.start(ac.FrameType.DEPTH)
        if ret_start != 0:
            self.cam.close()
            raise RuntimeError(f"Failed to start camera depth stream (error code: {ret_start})")
        
        print("Camera started successfully.")

    def process_camera_frame(self, depth_buf):
        # depth_buf is assumed to be in MILLIMETERS.
        # self.range is in MILLIMETERS.
        
        depth_buf_clamped = np.clip(depth_buf, 0.0, self.range)
        
        if self.range > 0:
            depth_normalized = (depth_buf_clamped / self.range) * 255.0
        else:
            print("Warning: Camera range is zero. Using default 4000mm for depth normalization.")
            # Assuming 4000mm as a fallback if self.range is somehow zero
            depth_normalized = (depth_buf_clamped / 4000.0) * 255.0 

        depth_normalized = depth_normalized.astype(np.uint8)

        # Convert to BGR (still grayscale visually, but 3-channel)
        bgr_frame = cv2.cvtColor(depth_normalized, cv2.COLOR_GRAY2BGR)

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
                frame_data = self.cam.requestFrame(200)
                if frame_data is None:
                    time.sleep(0.01)
                    continue

                if not isinstance(frame_data, ac.DepthData):
                    self.cam.releaseFrame(frame_data)
                    continue

                # depth_data is assumed to be a NumPy array of depth values in MILLIMETERS.
                depth_buf = frame_data.depth_data 
                if depth_buf is None or depth_buf.size == 0:
                    print("Warning: Received empty depth buffer.")
                    self.cam.releaseFrame(frame_data)
                    continue
                
                bgr_frame = self.process_camera_frame(depth_buf)
                if bgr_frame is None or bgr_frame.size == 0:
                    print("Warning: Processed frame is empty.")
                    self.cam.releaseFrame(frame_data)
                    continue

                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                rgb_frame.flags.writeable = False

                results = self.pose.process(rgb_frame)

                rgb_frame.flags.writeable = True 
                annotated_frame = bgr_frame.copy() 
                if results.pose_landmarks:
                    mp_drawing.draw_landmarks(
                        image=annotated_frame,
                        landmark_list=results.pose_landmarks,
                        connections=mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())

                curr_time = time.time()
                if prev_time > 0: 
                    fps = 1 / (curr_time - prev_time)
                    cv2.putText(annotated_frame, f"FPS: {int(fps)}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                prev_time = curr_time
                
                cv2.imshow("Real-time ToF MediaPipe Pose Estimation", annotated_frame)

                self.cam.releaseFrame(frame_data)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Quitting...")
                    break
        except Exception as e:
            print(f"An error occurred during execution: {e}")
            import traceback
            traceback.print_exc()
        finally:
            print("Stopping camera and cleaning up...")
            if hasattr(self, 'pose') and self.pose:
                self.pose.close()
            if hasattr(self, 'cam'):
                self.cam.stop()
                self.cam.close()
            cv2.destroyAllWindows()
            print("Cleanup complete.")

# --- Main Execution ---
if __name__ == "__main__":
    # IMPORTANT: Ensure CAMERA_RANGE at the top is set appropriately in MILLIMETERS.
    # For example, for a 4-meter range, set CAMERA_RANGE = 4000.0
    # For a 2-meter range, set CAMERA_RANGE = 2000.0
    try:
        estimator = RealtimePoseEstimatorMediaPipe()
        estimator.run()
    except RuntimeError as e:
        print(f"Initialization or runtime failed: {e}")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()
