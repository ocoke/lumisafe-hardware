from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from rich.console import Console

import src.app.device as device
import src.app.otp as requestOTP
import src.app.token as token
from src.app.fall import FallDetector
from src.app.notify import NotificationDispatcher
from src.vision.pose import PoseEstimator, ToFStream

# Load environment variables from .env
load_dotenv()

DEVICE_FILE = Path(".device")
DEVICE_KEY_FILE = Path(".device.key")


def write_secret_file(path: Path, value: str, console: Console) -> None:
    """Persist a secret value with restrictive permissions."""

    path.write_text(value, encoding="utf-8")
    try:
        path.chmod(0o600)
    except PermissionError:
        console.log(
            f"[yellow]Failed to tighten permissions for {path}. Please restrict access manually.[/yellow]"
        )


def validate_secret_file(path: Path, console: Console) -> None:
    """Warn if the secret file permissions are too permissive."""

    try:
        mode = path.stat().st_mode & 0o777
    except FileNotFoundError:
        return

    if mode != 0o600:
        console.log(
            f"[yellow]The secret file {path} has permissions {oct(mode)}; expected 0o600."
            " Restrict access to protect the device key.[/yellow]"
        )


def get_env(name: str, *, required: bool = False, default: Optional[str] = None) -> str:
    value = os.getenv(name, default)
    if required and (value is None or value == ""):
        raise ValueError(f"{name} must be set in environment variables.")
    return value or ""


def ensure_device_id(console: Console) -> str:
    if DEVICE_FILE.exists():
        device_id = DEVICE_FILE.read_text(encoding="utf-8").strip()
        if device_id:
            return device_id

    device_uuid = str(uuid.uuid4())
    DEVICE_FILE.write_text(device_uuid, encoding="utf-8")
    console.log(f"Generated new device identifier: {device_uuid}")
    return device_uuid


def ensure_binding(
    console: Console,
    endpoint: str,
    auth_secret: str,
    device_id: str,
    device_type: str,
) -> tuple[str, str]:
    if not DEVICE_KEY_FILE.exists():
        console.log("Device is not bound to a user.")
        console.log(
            "Please open Lumisafe App, 'Devices', and press the add button to enter the One-Time-Code to bind your device."
        )
        with console.status("[bold green]Requesting an One-Time Code..."):
            otp_code = requestOTP.requestOTP(auth_secret, device_id, endpoint)
        console.log(f"Your One-Time-Code is: [bold]{otp_code}")
        input("Press Enter after you have entered the One-Time-Code in the app...")

        attempts = 0
        bind_data: Optional[dict] = None
        with console.status("[bold green]Binding device..."):
            while not bind_data:
                try:
                    bind_data = device.bindDevice(otp_code, device_type, endpoint)
                except Exception as exc:  # pragma: no cover - interactive flow
                    attempts += 1
                    if attempts > 5:
                        raise RuntimeError("Binding failed after multiple attempts.") from exc
                    console.log(f"Binding failed ({exc}). Retrying...")
                    time.sleep(3)
                else:
                    break

        console.log("Device bound successfully.")
        device_key = str(bind_data["deviceKey"])
        write_secret_file(DEVICE_KEY_FILE, device_key, console)
        console.log("Stored device key for future sessions.")
        token_value = str(bind_data["token"])
        return token_value, device_key

    console.log("Device is already bound to a user.")
    validate_secret_file(DEVICE_KEY_FILE, console)
    device_key = DEVICE_KEY_FILE.read_text(encoding="utf-8").strip()
    if not device_key:
        raise RuntimeError("Device key file is empty. Please re-bind the device.")

    with console.status("[bold green]Refreshing token from stored device key..."):
        token_value = token.getToken(device_id, device_key, endpoint)
        return token_value, device_key


def parse_float(value: str, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_int(value: str, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def parse_bool(value: str, default: bool) -> bool:
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def run_pose_loop(
    console: Console,
    endpoint: str,
    device_id: str,
    device_key: str,
    token_value: str,
) -> None:
    model_path = get_env("POSE_MODEL_PATH", required=True)
    device_target = get_env("POSE_DEVICE", default="auto") or "auto"
    width_mult = parse_float(get_env("POSE_WIDTH_MULT", default="1.15"), 1.15)
    range_mm = parse_float(get_env("POSE_RANGE_MM", default="4000"), 4000.0)
    confidence_threshold = parse_float(get_env("POSE_CONFIDENCE_THRESHOLD", default="0.3"), 0.3)
    min_keypoints = parse_int(get_env("POSE_MIN_KEYPOINTS", default="6"), 6)
    use_softmax = parse_bool(get_env("POSE_USE_SOFTMAX", default="false"), False)
    roi_enabled = parse_bool(get_env("POSE_USE_ROI", default="true"), True)
    roi_conf = parse_int(get_env("POSE_ROI_CONF", default="30"), 30)
    roi_depth_min = parse_int(get_env("POSE_ROI_DEPTH_MIN", default="300"), 300)
    roi_depth_max = parse_int(get_env("POSE_ROI_DEPTH_MAX", default="3000"), 3000)
    roi_kernel = parse_int(get_env("POSE_ROI_KERNEL", default="5"), 5)
    roi_close = parse_int(get_env("POSE_ROI_CLOSE", default="1"), 1)
    roi_dilate = parse_int(get_env("POSE_ROI_DILATE", default="0"), 0)
    roi_min_area = parse_int(get_env("POSE_ROI_MIN_AREA", default="200"), 200)
    threads = parse_int(get_env("POSE_THREADS", default="4"), 4)
    rotate = not parse_bool(get_env("POSE_NO_ROTATE", default="false"), False)

    fall_window_seconds = parse_float(get_env("FALL_WINDOW_SECONDS", default="3"), 3.0)
    fall_target_fps = parse_float(get_env("FALL_TARGET_FPS", default="8"), 8.0)

    token_refresh_interval = parse_int(get_env("TOKEN_REFRESH_INTERVAL", default=str(55 * 60)), 55 * 60)

    console.log("Initializing pose estimator...")
    estimator = PoseEstimator(
        model_path,
        device=device_target,
        width_mult=width_mult,
        range_mm=range_mm,
        use_softmax=use_softmax,
        confidence_threshold=confidence_threshold,
        min_keypoints=min_keypoints,
        use_roi=roi_enabled,
        roi_confidence=roi_conf,
        roi_depth_min=roi_depth_min,
        roi_depth_max=roi_depth_max,
        roi_kernel=roi_kernel,
        roi_close=roi_close,
        roi_dilate=roi_dilate,
        roi_min_area=roi_min_area,
        threads=threads,
    )

    console.log("Opening ToF stream...")
    stream = ToFStream(range_mm=range_mm, rotate_180=rotate)
    stream.open()
    console.log("ToF stream started.")

    fall_detector = FallDetector(window_seconds=fall_window_seconds, target_fps=fall_target_fps)
    console.log(
        f"Fall detector buffer initialized for {fall_window_seconds:.1f}s window (~{fall_detector.window_size} frames)."
    )

    notifier = NotificationDispatcher(endpoint=endpoint, device_id=device_id)

    last_token_refresh = time.time()
    last_metrics_log = time.time()
    frame_counter = 0
    inference_total_ms = 0.0

    console.log("Starting main inference loop. Press Ctrl+C to exit.")
    try:
        while True:
            depth, conf = stream.get()
            if depth is None or conf is None:
                time.sleep(0.01)
                continue

            pose_result = estimator.process(depth, conf)
            if pose_result is None:
                time.sleep(0.01)
                continue

            fall_detector.add_frame(pose_result)
            frame_counter += 1
            inference_total_ms += pose_result.inference_ms

            detection = fall_detector.detect()
            if detection and detection.triggered:
                console.log(
                    "[bold red]Fall detection triggered[/bold red] (notification pipeline not yet implemented)."
                )
                notifier.handle_detection(detection, token=token_value)

            now = time.time()
            if now - last_metrics_log >= 5:
                fps = frame_counter / (now - last_metrics_log)
                avg_inference = (inference_total_ms / frame_counter) if frame_counter else 0.0
                console.log(
                    f"Pose pipeline running at {fps:.2f} FPS (avg inference {avg_inference:.2f} ms, valid kp {pose_result.valid_keypoints})."
                )
                frame_counter = 0
                inference_total_ms = 0.0
                last_metrics_log = now

            if now - last_token_refresh >= token_refresh_interval:
                try:
                    token_value = token.updateToken(token_value, endpoint)
                    console.log("Token refreshed via /auth/token.")
                except Exception as refresh_error:  # pragma: no cover - network dependent
                    console.log(
                        f"[yellow]Token refresh with existing JWT failed ({refresh_error}); retrying with device key.[/yellow]"
                    )
                    token_value = token.getToken(device_id, device_key, endpoint)
                    console.log("Token refreshed via /token using device credentials.")
                finally:
                    last_token_refresh = now
    except KeyboardInterrupt:  # pragma: no cover - runtime exit
        console.log("Stopping runtime loop (Ctrl+C pressed).")
    finally:
        stream.close()
        console.log("ToF stream closed.")


def main() -> None:
    console = Console()

    endpoint = get_env("API_ENDPOINT", required=True)
    auth_secret = get_env("OTP_SECRET", required=True)
    device_type = get_env("DEVICE_TYPE", default="edge-pose-v5") or "edge-pose-v5"

    device_id = ensure_device_id(console)
    token_value, device_key = ensure_binding(
        console, endpoint, auth_secret, device_id, device_type
    )
    console.log("[bold green]Token acquired successfully.")

    run_pose_loop(console, endpoint, device_id, device_key, token_value)


if __name__ == "__main__":
    main()
