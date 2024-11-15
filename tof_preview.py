import signal
import sys
import traceback
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import cv2
import numpy as np
import threading
import queue
import ArducamDepthCamera as ac

# Signal handler for graceful shutdown
def signal_handler(sig, frame):
    print('Closing application...')
    sys.exit(0)

# Function to draw landmarks on the image
def draw_landmarks_on_image(rgb_image, detection_result):
    pose_landmarks_list = detection_result.pose_landmarks
    annotated_image = np.copy(rgb_image)

    for pose_landmarks in pose_landmarks_list:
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
            solutions.drawing_styles.get_default_pose_landmarks_style()
        )
    return annotated_image

def main():
    # Set up signal handling
    signal.signal(signal.SIGINT, signal_handler)

    cam = None
    try:
        cam = ac.ArducamCamera()

        if not cam.open(ac.TOFConnect.CSI, 0):
            print("Failed to open camera")
            return

        if not cam.start(ac.TOFOutput.DEPTH):
            print("Failed to start camera")
            return

        r = cam.getControl(ac.TOFControl.RANGE)
        if r <= 0:
            print("Invalid range value")
            return

        # Queues for inter-thread communication
        frame_queue = queue.Queue(maxsize=10)
        result_queue = queue.Queue(maxsize=10)

        # Event to signal threads to stop
        stop_event = threading.Event()

        # Thread to capture frames
        def capture_frames():
            while not stop_event.is_set():
                frame = cam.requestFrame(200)
                if frame is None or not isinstance(frame, ac.DepthData):
                    continue

                depth_buf = frame.getDepthData()
                if depth_buf is None or depth_buf.size == 0:
                    cam.releaseFrame(frame)
                    continue

                result_image = (depth_buf * (255.0 / r)).astype(np.uint8)
                rgb_frame = cv2.cvtColor(result_image, cv2.COLOR_GRAY2RGB)

                if rgb_frame is None or rgb_frame.size == 0:
                    cam.releaseFrame(frame)
                    continue

                # Put the frame into the queue
                try:
                    frame_queue.put(rgb_frame, timeout=1)
                except queue.Full:
                    pass  # Drop the frame if the queue is full

                cam.releaseFrame(frame)

        # Thread to process frames
        def process_frames():
            # Mediapipe pose landmarker setup
            BaseOptions = mp.tasks.BaseOptions
            PoseLandmarker = mp.tasks.vision.PoseLandmarker
            PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
            VisionRunningMode = mp.tasks.vision.RunningMode
            model_path = './models/pose_landmarker_lite.task'

            options = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=VisionRunningMode.LIVE_STREAM,
                result_callback=lambda result, output_image, timestamp_ms: result_queue.put((result, output_image))
            )

            with PoseLandmarker.create_from_options(options) as landmarker:
                frame_timestamp_ms = 0
                while not stop_event.is_set():
                    try:
                        rgb_frame = frame_queue.get(timeout=1)
                    except queue.Empty:
                        continue  # No frame to process

                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    landmarker.detect_async(mp_image, int(frame_timestamp_ms))
                    frame_timestamp_ms += 200

        # Thread to display frames
        def display_frames():
            while not stop_event.is_set():
                try:
                    result, output_image = result_queue.get(timeout=1)
                except queue.Empty:
                    continue  # No result to display

                if output_image is not None:
                    annotated_image = draw_landmarks_on_image(
                        output_image.numpy_view(), result
                    )
                    cv2.imshow("Annotated Image", cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    stop_event.set()
                    break

        # Start threads
        threads = [
            threading.Thread(target=capture_frames, name='CaptureThread'),
            threading.Thread(target=process_frames, name='ProcessThread'),
            threading.Thread(target=display_frames, name='DisplayThread'),
        ]

        for thread in threads:
            thread.start()

        # Wait for threads to complete
        for thread in threads:
            thread.join()

    except Exception as e:
        print(f"Error occurred: {e}")
        traceback.print_exc()

    finally:
        if cam is not None:
            try:
                cam.stop()
                cam.close()
            except Exception as e:
                print(f"Error closing camera: {e}")
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()