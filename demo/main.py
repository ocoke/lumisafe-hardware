import ArducamDepthCamera as ac
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
import time

# --- Assuming model.py is in the same directory or Python path ---
# If not, adjust the import path accordingly
try:
    from model import PoseResNet, BasicBlock
except ImportError:
    print("Error: Could not import PoseResNet and BasicBlock.")
    print("Please ensure 'model.py' from the 'tof-pose-landmarker' repository is accessible.")
    exit()
# --- ---

# --- Configuration ---
MODEL_WEIGHTS_PATH = "pose_resnet.pth"  # Path to your trained model weights
NUM_LANDMARKS = 15 # Number of landmarks your model predicts
MODEL_INPUT_SIZE = (240, 180) # (height, width) - expected input size for the model
CAMERA_RANGE = 4 # Set camera range (e.g., 4 meters)
ROTATE_IMAGE = True # Set to True if your camera feed needs 180-degree rotation

# --- Model Loading ---
def load_pose_model(weights_path):
    print(f"Loading model from {weights_path}...")
    model = PoseResNet(BasicBlock, [2, 2, 2, 2], num_joints=NUM_LANDMARKS)
    try:
        # Load weights, mapping to CPU if CUDA is not available or not needed
        model.load_state_dict(torch.load(weights_path, map_location=torch.device('cpu')))
        model.eval() # Set model to evaluation mode
        print("Model loaded successfully.")
        return model
    except FileNotFoundError:
        print(f"Error: Model weights file not found at {weights_path}")
        exit()
    except Exception as e:
        print(f"Error loading model weights: {e}")
        exit()

# --- Image Preprocessing ---
def preprocess_for_model(pil_image):
    transform = transforms.Compose([
        transforms.Resize(MODEL_INPUT_SIZE),
        transforms.ToTensor(),
        # Add normalization if your model was trained with it
        # transforms.Normalize(mean=[0.5], std=[0.5]) # Example for grayscale
    ])
    img_tensor = transform(pil_image).unsqueeze(0) # Add batch dimension
    return img_tensor

# --- Landmark Extraction ---
def get_landmarks_from_heatmaps(heatmaps, heatmap_h, heatmap_w):
    """Extracts landmark locations from heatmaps."""
    landmarks = []
    # Remove batch dimension and convert to NumPy array
    heatmaps_np = heatmaps.squeeze(0).detach().cpu().numpy()
    num_landmarks_detected = heatmaps_np.shape[0]

    if num_landmarks_detected != NUM_LANDMARKS:
        print(f"Warning: Model output {num_landmarks_detected} heatmaps, expected {NUM_LANDMARKS}")
        # Handle mismatch if necessary, e.g., padding or error

    for i in range(min(num_landmarks_detected, NUM_LANDMARKS)):
        # Find the coordinates of the maximum value in the heatmap
        y, x = np.unravel_index(np.argmax(heatmaps_np[i]), (heatmap_h, heatmap_w))
        landmarks.append((x, y)) # Append as (x, y)

    # If fewer landmarks were detected than expected, you might want to append placeholders
    while len(landmarks) < NUM_LANDMARKS:
        landmarks.append((-1, -1)) # Indicate missing landmark

    return landmarks

# --- Visualization ---
def draw_landmarks(frame, landmarks, heatmap_w, heatmap_h):
    """Draws landmarks on the frame."""
    img_h, img_w = frame.shape[:2]

    for (x, y) in landmarks:
        if x == -1 and y == -1: # Skip missing landmarks
            continue
        # Scale landmark coordinates from heatmap size to original frame size
        orig_x = int(x * img_w / heatmap_w)
        orig_y = int(y * img_h / heatmap_h)

        # Draw a circle at the landmark position
        cv2.circle(frame, (orig_x, orig_y), 3, (0, 255, 0), -1) # Green circle, radius 3
    return frame

# --- Main Application Class ---
class RealtimePoseEstimator:
    def __init__(self, model):
        self.cam = ac.ArducamCamera()
        self.model = model
        self.range = CAMERA_RANGE

    def setup_camera(self):
        print("Opening camera...")
        ret = self.cam.open(ac.Connection.CSI, 0) # Adjust CSI port if needed
        if not ret:
            raise RuntimeError("Failed to open camera")

        self.cam.setControl(ac.Control.RANGE, self.range)
        print(f"Camera range set to {self.range} meters.")

        ret = self.cam.start(ac.FrameType.DEPTH)
        if not ret:
            self.cam.close()
            raise RuntimeError("Failed to start camera depth stream")
        print("Camera started successfully.")
        # Update range in case it was adjusted by the driver
        self.range = self.cam.getControl(ac.Control.RANGE)


    def process_camera_frame(self, depth_buf):
        # Convert depth data to a displayable grayscale image
        # Normalize depth buffer to 0-255 range for visualization
        depth_vis = (depth_buf * (255.0 / self.range)).astype(np.uint8)
        # Convert grayscale to BGR for OpenCV display and drawing color landmarks
        bgr_frame = cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2BGR)

        if ROTATE_IMAGE:
            bgr_frame = cv2.rotate(bgr_frame, cv2.ROTATE_180)

        return bgr_frame

    def run(self):
        self.setup_camera()
        print("\nStarting real-time pose estimation...")
        print("Press 'q' to quit.")

        try:
            while True:
                # Request frame from camera
                frame_data = self.cam.requestFrame(200) # 200ms timeout
                if frame_data is None:
                    print("Warning: Timed out waiting for frame.")
                    time.sleep(0.1)
                    continue

                if not isinstance(frame_data, ac.DepthData):
                     print("Warning: Received non-depth data frame, skipping.")
                     self.cam.releaseFrame(frame_data)
                     continue

                # --- Get Depth Data ---
                depth_buf = frame_data.depth_data # This is the raw depth data (likely float)

                # --- Process for Display ---
                display_frame = self.process_camera_frame(depth_buf)

                # --- Prepare for Model ---
                # Convert the *processed* frame (before drawing) to PIL for transforms
                # Ensure it's grayscale as the model expects
                if display_frame.shape[2] == 3: # If it's BGR
                   gray_frame_for_model = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
                else: # If it's already grayscale
                    gray_frame_for_model = display_frame.copy()

                pil_image = Image.fromarray(gray_frame_for_model)
                input_tensor = preprocess_for_model(pil_image)

                # --- Run Inference ---
                with torch.no_grad():
                    outputs = self.model(input_tensor) # Output is heatmaps

                # --- Extract Landmarks ---
                # Get heatmap dimensions from the output tensor
                _, _, heatmap_h, heatmap_w = outputs.shape
                pred_landmarks = get_landmarks_from_heatmaps(outputs, heatmap_h, heatmap_w)

                # --- Draw Landmarks ---
                display_frame_with_landmarks = draw_landmarks(display_frame.copy(), pred_landmarks, heatmap_w, heatmap_h)

                # --- Display ---
                cv2.imshow("Real-time ToF Pose Estimation", display_frame_with_landmarks)

                # --- Cleanup and Key Handling ---
                self.cam.releaseFrame(frame_data)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("Quitting...")
                    break

        except Exception as e:
            print(f"An error occurred: {e}")
        finally:
            print("Stopping camera and cleaning up...")
            self.cam.stop()
            self.cam.close()
            cv2.destroyAllWindows()
            print("Cleanup complete.")

# --- Main Execution ---
if __name__ == "__main__":
    pose_model = load_pose_model(MODEL_WEIGHTS_PATH)
    if pose_model:
        estimator = RealtimePoseEstimator(pose_model)
        estimator.run()