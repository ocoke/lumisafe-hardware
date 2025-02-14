# Training Data Capturing Process

## Getting Started

1. Open a terminal and navigate to this folder:

```bash
cd training
```

2. Make sure you have installed Python, OpenCV, MediaPipe, and rpi-lgpio.
3. Verify your camera and GPIO connections.

## Setup

- The following directories will be created automatically:
  - tof_images
  - rgb_images
  - annotations

## Running the Capture Process

### ToF Data Capture

Run:

```bash
python tof.py
```

Manual Controls:
- 'r' to toggle recording
- 's' to save a frame
- 'q' to quit

### RGB Data Capture

Run:

```bash
python rgb.py
```

Features:
- Captures and crops RGB images (4:3 centered)
- Detects poses with MediaPipe
- Saves images and JSON annotations

## Uploading
New images are automatically uploaded (if 600 seconds have passed):
- ToF: /upload_tof
- RGB: /upload_rgb
