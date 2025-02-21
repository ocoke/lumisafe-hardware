import ArducamDepthCamera as ac
import cv2
import numpy as np
import os
import time
from datetime import datetime
from uploader import get_latest_image, upload_image

import lgpio  # <-- rpi-lgpio for GPIO input

last_uploaded_path = None
last_uploaded_mtime = 0
CHECK_INTERVAL = 10
FOLDER = "training_data/tof_images"
class DataCollector:
    def __init__(self):
        # Create directories for data
        self.base_dir = "training_data"
        self.image_dir = os.path.join(self.base_dir, "tof_images")
        os.makedirs(self.image_dir, exist_ok=True)

        # Initialize camera
        self.cam = ac.ArducamCamera()
        self.is_recording = False
        self.frame_count = 0
        self.start_time = None

        # ----- GPIO Setup -----
        self.chip = 0        # /dev/gpiochip0
        self.gpio_in = 4     # BCM pin 4 on Pi 4
        self.h = lgpio.gpiochip_open(self.chip)
        # Claim as input
        lgpio.gpio_claim_input(self.h, self.gpio_in)
        # We'll track rising edges manually in the loop:
        self.prev_state = 0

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
        # Rotate 180 if needed
        return cv2.rotate(rgb_frame, cv2.ROTATE_180)

    def save_frame(self, frame):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"frame_{timestamp}.png"
        filepath = os.path.join(self.image_dir, filename)
        cv2.imwrite(filepath, frame)
        return filename

    def run(self):
        self.setup_camera()
        global last_uploaded_path, last_uploaded_mtime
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

                # Copy for display
                display_frame = processed_frame.copy()

                # If recording, show indicator
                if self.is_recording:
                    cv2.putText(display_frame, "Recording", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    # Example: we also do timed captures if is_recording, etc.

                # ----- GPIO CHECK -----
                current_state = lgpio.gpio_read(self.h, self.gpio_in)
                # Check for rising edge: prev_state=0, current_state=1
                if self.prev_state == 0 and current_state == 1:
                    # Trigger single capture
                    time.sleep(0.1)
                    filename = self.save_frame(processed_frame)
                    print(f"GPIO Trigger -> Captured: {filename}")
                    latest_image = get_latest_image(FOLDER)
                    if latest_image:
                        mtime = os.path.getmtime(latest_image)
                        if latest_image != last_uploaded_path and mtime > last_uploaded_mtime + 600:
                            print(f"Found new image: {latest_image}")
                            upload_image(latest_image, "/upload_tof")
                            last_uploaded_path = latest_image
                            last_uploaded_mtime = mtime
                        else:
                            print("No new image to upload.")

                self.prev_state = current_state
                # ----------------------

                # Display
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
                    filename = self.save_frame(processed_frame)
                    print(f"Saved single frame: {filename}")

                self.cam.releaseFrame(frame)

        finally:
            self.cam.stop()
            self.cam.close()
            lgpio.gpiochip_close(self.h)  # <-- cleanup
            cv2.destroyAllWindows()

if __name__ == "__main__":
    collector = DataCollector()
    collector.run()
