import ArducamDepthCamera as ac
import cv2
import numpy as np
import os
import time
from datetime import datetime

class DataCollector:
    def __init__(self):
        # Create directories for storing data
        self.base_dir = "training_data"
        self.image_dir = os.path.join(self.base_dir, "images")
        os.makedirs(self.image_dir, exist_ok=True)
        
        # Initialize camera
        self.cam = ac.ArducamCamera()
        self.is_recording = False
        self.frame_count = 0
        self.start_time = None
        
    def setup_camera(self):
        ret = self.cam.open(ac.Connection.CSI, 0)
        self.cam.setControl(ac.Control.RANGE, 4)
        if not ret:
            raise RuntimeError("Failed to open camera")
        
        ret = self.cam.start(ac.FrameType.DEPTH)
        if not ret:
            raise RuntimeError("Failed to start camera")
            
        self.range = self.cam.getControl(ac.Control.RANGE)

    def process_frame(self, depth_buf):
        # Convert depth data to visible image
        result_image = (depth_buf * (255.0 / self.range)).astype(np.uint8)
        rgb_frame = cv2.cvtColor(result_image, cv2.COLOR_GRAY2RGB)
        return cv2.rotate(rgb_frame, cv2.ROTATE_180)

    def save_frame(self, frame):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"frame_{timestamp}.png"
        filepath = os.path.join(self.image_dir, filename)
        cv2.imwrite(filepath, frame)
        return filename

    def run(self):
        self.setup_camera()
        
        print("Data Collection Controls:")
        print("'r' - Start/Stop recording")
        print("'q' - Quit")
        print("'s' - Save single frame")
        
        try:
            while True:
                # Clear buffer
                while True:
                    old_frame = self.cam.requestFrame(0)
                    if old_frame is None:
                        break
                    self.cam.releaseFrame(old_frame)

                # Get new frame
                frame = self.cam.requestFrame(200)
                
                if frame is None or not isinstance(frame, ac.DepthData):
                    continue

                depth_buf = frame.depth_data
                processed_frame = self.process_frame(depth_buf)
                
                # Create a copy for display purposes
                display_frame = processed_frame.copy()
                
                # Draw recording indicator only on display frame
                if self.is_recording:
                    cv2.putText(display_frame, "Recording", (10, 30),
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
                    # Save original frame (without text) if recording
                    if time.time() - self.start_time >= 0.5:  # Save every 0.5 seconds
                        filename = self.save_frame(processed_frame)  # Save the clean frame
                        print(f"Saved {filename}")
                        self.frame_count += 1
                        self.start_time = time.time()

                # Display frame with indicators
                cv2.imshow("Depth Camera Feed", display_frame)
                
                # Handle key events
                key = cv2.waitKey(1)
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self.is_recording = not self.is_recording
                    if self.is_recording:
                        print("Recording started")
                        self.start_time = time.time()
                    else:
                        print(f"Recording stopped. Captured {self.frame_count} frames")
                        self.frame_count = 0
                elif key == ord('s'):
                    filename = self.save_frame(processed_frame)  # Save the clean frame
                    print(f"Saved single frame: {filename}")

                self.cam.releaseFrame(frame)

        finally:
            self.cam.stop()
            self.cam.close()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    collector = DataCollector()
    collector.run()
