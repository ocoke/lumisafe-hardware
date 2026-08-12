from __future__ import annotations

import logging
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
from src.app.ping import ping as ping_server, update_uptime
from src.app.cloud_settings import fetch_cloud_settings, store_cloud_settings, upload_cloud_settings, load_local_settings

logger = logging.getLogger(__name__)

# Load environment variables from .env
load_dotenv()

DEVICE_FILE = Path(".device")
DEVICE_KEY_FILE = Path(".device.key")


class ModelInitializationError(RuntimeError):
    """A configured local model/backend failed startup validation."""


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
    value = os.getenv(name)
    if required and (value is None or value == ""):
        logger.warning("Environment variable %s is not set; continuing with default.", name)
    if value is None or value == "":
        settings = load_local_settings()
        value = settings.get(name, default)
        if value is None:
            return default
        return value
    if value:
        return value
    return default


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
        otp_code: Optional[str] = None
        attempts = 0
        with console.status("[bold green]Requesting an One-Time Code..."):
            while otp_code is None and attempts < 5:
                otp_code = requestOTP.requestOTP(auth_secret, device_id, endpoint)
                if otp_code is None:
                    attempts += 1
                    console.log(
                        f"[yellow]Failed to retrieve OTP (attempt {attempts}). Retrying shortly...[/yellow]"
                    )
                    time.sleep(3)

        if otp_code is None:
            console.log("[yellow]Unable to retrieve OTP after multiple attempts. Binding aborted.[/yellow]")
            return "", ""

        console.log(f"Your One-Time-Code is: [bold]{otp_code}[/bold]")
        input("Press Enter after you have entered the One-Time-Code in the app...")

        bind_attempts = 0
        bind_data: Optional[dict] = None
        with console.status("[bold green]Binding device..."):
            while bind_data is None and bind_attempts < 5:
                bind_data = device.bindDevice(otp_code, device_type, endpoint)
                if bind_data is None:
                    bind_attempts += 1
                    console.log(
                        f"[yellow]Binding attempt {bind_attempts} failed. Retrying...[/yellow]"
                    )
                    time.sleep(3)

        if bind_data is None:
            console.log("[yellow]Device binding failed after multiple attempts. Please retry later.[/yellow]")
            return "", ""

        console.log("Device bound successfully.")
        device_key_value = bind_data.get("deviceKey") if isinstance(bind_data, dict) else ""
        device_key = str(device_key_value) if device_key_value else ""
        if device_key:
            write_secret_file(DEVICE_KEY_FILE, device_key, console)
            console.log("Stored device key for future sessions.")
        else:
            console.log("[yellow]Binding response missing device key; skipping persistence.[/yellow]")
        token_raw = bind_data.get("token") if isinstance(bind_data, dict) else ""
        token_value = str(token_raw) if token_raw else ""
        return token_value, device_key

    console.log("Device is already bound to a user.")
    validate_secret_file(DEVICE_KEY_FILE, console)
    device_key = DEVICE_KEY_FILE.read_text(encoding="utf-8").strip()
    if not device_key:
        console.log("[yellow]Device key file is empty. Please re-bind the device.[/yellow]")
        return "", ""

    with console.status("[bold green]Refreshing token from stored device key..."):
        token_value = token.getToken(device_id, device_key, endpoint)

    if not token_value:
        console.log("[yellow]Failed to refresh token using stored device key.[/yellow]")
        token_value = ""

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


def parse_bool(value: str | bool, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return value.lower() in {"1", "true", "yes", "on"}


def run_pose_loop(
    console: Console,
    endpoint: str,
    device_id: str,
    device_key: str,
    token_value: str,
) -> None:
    pose_backend = get_env("POSE_BACKEND", default="yolo_v9") or "yolo_v9"
    model_path = get_env("POSE_MODEL_PATH", default="models/pose/v9_fp32.pt")
    device_target = get_env("POSE_DEVICE", default="cpu") or "cpu"
    width_mult = parse_float(get_env("POSE_WIDTH_MULT", default="1.15"), 1.15)
    range_mm = parse_float(get_env("POSE_RANGE_MM", default="4000"), 4000.0)
    pose_detection_confidence = parse_float(
        get_env("POSE_DETECTION_CONFIDENCE", default="0.25"), 0.25
    )
    confidence_threshold = parse_float(get_env("POSE_CONFIDENCE_THRESHOLD", default="0.25"), 0.25)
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
    med_window = parse_int(get_env("POSE_MED_WINDOW", default="3"), 3)
    ema = parse_float(get_env("POSE_EMA", default="0.2"), 0.2)
    rotate = not parse_bool(get_env("POSE_NO_ROTATE", default="false"), False)
    pose_filter_profile = get_env("POSE_FILTER_PROFILE", default="none") or "none"

    fall_backend = get_env("FALL_BACKEND", default="legacy_gru") or "legacy_gru"
    fall_window_seconds = parse_float(get_env("FALL_WINDOW_SECONDS", default="3"), 3.0)
    fall_target_fps = parse_float(get_env("FALL_TARGET_FPS", default="8"), 8.0)
    fall_model_path = get_env("FALL_MODEL_PATH", default="")
    fall_model_device = get_env("FALL_MODEL_DEVICE", default="auto") or "auto"
    fall_threshold = parse_float(get_env("FALL_THRESHOLD", default="0.5"), 0.5)
    fall_min_kps = parse_int(get_env("FALL_MODEL_MIN_KP", default=str(min_keypoints)), min_keypoints)
    fall_heatmap_thresh = parse_float(get_env("FALL_MODEL_HEATMAP_THRESH", default="0.3"), 0.30)
    fall_feature_ema = parse_float(get_env("FALL_MODEL_EMA", default="0.0"), 0.0)
    fall_seq_default = max(1, int(round(fall_window_seconds * fall_target_fps)))
    fall_sequence_length = parse_int(get_env("FALL_SEQUENCE_LENGTH", default=str(fall_seq_default)), fall_seq_default)
    fall_cooldown_seconds = parse_float(get_env("FALL_COOLDOWN_SECONDS", default="30"), 30.0)
    fall_min_valid_ratio = parse_float(
        get_env("FALL_MIN_VALID_FRAME_RATIO", default="0.70"), 0.70
    )
    fall_max_interpolation_gap = parse_float(
        get_env("FALL_MAX_INTERPOLATION_GAP_SECONDS", default="0.25"), 0.25
    )
    fall_reset_gap = parse_float(get_env("FALL_RESET_GAP_SECONDS", default="1.0"), 1.0)
    fall_reset_absence = parse_float(
        get_env("FALL_RESET_ABSENCE_SECONDS", default="1.0"), 1.0
    )

    token_refresh_interval = parse_int(get_env("TOKEN_REFRESH_INTERVAL", default=(55 * 60)), 55 * 60)
    ping_interval_seconds = parse_int(get_env("PING_INTERVAL_SECONDS", default=(1 * 60)), 1 * 60)
    update_settings_interval_seconds = parse_int(get_env("UPDATE_SETTINGS_INTERVAL_SECONDS", default=(1 * 30)), 1 * 30)
    

   
    current_settings = load_local_settings()
    console.log("Initializing pose estimator...")
    try:
        estimator = PoseEstimator(
            model_path,
            backend=pose_backend,
            device=device_target,
            detection_confidence=pose_detection_confidence,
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
            med_window=med_window,
            ema=ema,
            filter_profile=pose_filter_profile,
        )

        fall_detector = FallDetector(
            backend=fall_backend,
            window_seconds=fall_window_seconds,
            target_fps=fall_target_fps,
            model_path=fall_model_path or None,
            model_device=fall_model_device,
            threshold=fall_threshold,
            min_keypoints=fall_min_kps,
            heatmap_threshold=fall_heatmap_thresh,
            feature_ema=fall_feature_ema,
            sequence_length=fall_sequence_length,
            min_valid_frame_ratio=fall_min_valid_ratio,
            max_interpolation_gap_seconds=fall_max_interpolation_gap,
            reset_gap_seconds=fall_reset_gap,
            reset_absence_seconds=fall_reset_absence,
        )
    except Exception as exc:
        raise ModelInitializationError(
            f"pose backend={pose_backend} model={model_path!r}; "
            f"fall backend={fall_backend} model={fall_model_path!r}: {exc}"
        ) from exc
    console.log(
        f"Fall detector initialized: backend={fall_backend}, "
        f"{fall_detector.sequence_length} samples at {fall_detector.target_fps:g} Hz."
    )
    if fall_detector.classifier is None:
        console.log("[yellow]Fall classifier intentionally disabled.[/yellow]")

    notifier = NotificationDispatcher(endpoint=endpoint, device_id=device_id)

    console.log("Opening ToF stream...")
    stream = ToFStream(range_mm=range_mm, rotate_180=rotate)
    if not stream.open():
        console.log("[yellow]Failed to open ToF stream. Pose loop will exit.[/yellow]")
        stream.close()
        return
    console.log("ToF stream started.")

    last_token_refresh = time.time()
    last_ping = time.time()
    last_settings_update = time.time()
    fall_cooldown_until = 0.0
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

            captured_epoch = time.time()
            captured_monotonic = time.monotonic()
            pose_result = estimator.process(
                depth,
                conf,
                timestamp=captured_epoch,
                monotonic_timestamp=captured_monotonic,
            )
            if pose_result is None:
                time.sleep(0.01)
                continue

            fall_detector.add_frame(pose_result)
            frame_counter += 1
            inference_total_ms += pose_result.inference_ms

            now = time.time()
            detection = fall_detector.detect()
            if detection and detection.triggered:
                cooldown_active = now < fall_cooldown_until
                if cooldown_active:
                    console.log("[yellow]Fall detection suppressed (cooldown active).[/yellow]")
                else:
                    console.log(
                        "[bold red]Fall detection triggered[/bold red]."
                    )
                    notifier.handle_detection(detection, token=token_value)
                    fall_cooldown_until = now + max(0.0, fall_cooldown_seconds)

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
                refreshed = token.updateToken(token_value, endpoint) if token_value else None
                if refreshed:
                    token_value = refreshed
                    console.log("Token refreshed via /auth/token.")
                else:
                    console.log(
                        "[yellow]Token refresh with existing JWT failed; retrying with device key.[/yellow]"
                    )
                    refreshed = token.getToken(device_id, device_key, endpoint)
                    if refreshed:
                        token_value = refreshed
                        console.log("Token refreshed via /token using device credentials.")
                    else:
                        console.log(
                            "[yellow]Token refresh via device credentials also failed.[/yellow]"
                        )
                last_token_refresh = now

            if token_value and now - last_ping >= ping_interval_seconds:
                if not ping_server(endpoint, token_value):
                    console.log("[yellow]Heartbeat ping failed; will retry automatically.[/yellow]")
                last_ping = now
            
            if token_value and now - last_settings_update >= update_settings_interval_seconds:
                console.log("Updating cloud settings...")
                cloud_settings = fetch_cloud_settings(endpoint, token_value)
                if cloud_settings:
                    if cloud_settings != current_settings:
                        store_cloud_settings(cloud_settings)
                        console.log("Cloud settings updated successfully. Exiting to apply new settings.")
                        return
                else:
                    console.log("[yellow]Failed to update cloud settings.[/yellow]")
                last_settings_update = now
                
    except KeyboardInterrupt:  # pragma: no cover - runtime exit
        console.log("Stopping runtime loop (Ctrl+C pressed).")
        raise
    finally:
        stream.close()
        console.log("ToF stream closed.")


def main() -> None:
    console = Console()
    

    endpoint = get_env("API_ENDPOINT", required=True)
    auth_secret = get_env("OTP_SECRET", required=True)
    device_type = get_env("DEVICE_TYPE", default="lumisafe-s1-p") or "lumisafe-s1-p"
    ping_interval_seconds = parse_int(get_env("PING_INTERVAL_SECONDS", default=str(1 * 60)), 1 * 60)
    

    device_id = ensure_device_id(console)
    token_value, device_key = ensure_binding(
        console, endpoint, auth_secret, device_id, device_type
    )
    if token_value:
        console.log("[bold green]Token acquired successfully.[/bold green]")
    else:
        console.log(
            "[yellow]Token could not be acquired during startup. Continuing with limited functionality.[/yellow]"
        )

    # Fetch and store cloud settings
    console.log("Fetching cloud settings...")
    cloud_settings = fetch_cloud_settings(endpoint, token_value)
    if cloud_settings:
        store_cloud_settings(cloud_settings)
        console.log("Cloud settings fetched and stored successfully.")
    else:
        # upload local settings to cloud
        upload_cloud_settings(endpoint, token_value)
        console.log("[yellow]Failed to fetch cloud settings.[/yellow]")

    

    while True:
        # update the system uptime on the server
        update_uptime(ping_interval_seconds, device_id, endpoint, token_value)
        try:
            run_pose_loop(console, endpoint, device_id, device_key, token_value)
        except ModelInitializationError as exc:
            console.log(f"[red]Model initialization failed: {exc}[/red]")
            raise SystemExit(1) from exc
        except KeyboardInterrupt:
            console.log("Exiting main program (Ctrl+C pressed).")
            break
        except Exception as exc:
            console.log(f"[red]Error: {exc}[/red]")
            console.log("[red]An unexpected error occurred in the pose loop. Restarting...[/red]")
        time.sleep(1)


if __name__ == "__main__":
    main()
