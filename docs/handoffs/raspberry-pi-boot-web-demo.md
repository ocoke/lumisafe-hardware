# Handoff: Raspberry Pi Boot-to-Inference Web Demo

- **Prepared:** 2026-08-13
- **Repository baseline:** branch `v2`, commit `7da9c6499111dcbf220102a366bd4dd04a77ee1b`
- **Target host:** Raspberry Pi, hostname `raspberrypi`
- **Service user:** `junyu`
- **Repository:** `/home/junyu/h26`
- **Python:** `/usr/bin/python3`
- **Browser URL:** `http://raspberrypi.local:8080/` by default; explicit fallback `http://raspberrypi.local:8765/` only if port 8080 cannot be released
- **Network policy:** local inference and preview start without network; cloud activity is background/best-effort
- **Preview security decision:** read-only, unauthenticated HTTP on the trusted demo hotspot
- **Entry-point decision:** leave `main.py` unchanged; add `demo.py` and start it from a system-level `systemd` unit

## 1. Required outcome

After power is applied, without a user login or terminal command, the Pi must:

1. start a system-level service during `multi-user.target`;
2. run `/usr/bin/python3 -u /home/junyu/h26/demo.py` as user `junyu`;
3. load the same `.env`, cached `.settings`, pose-v9 model, GRU fall backend, temporal window, threshold policy, cooldown, and notification contract used by the existing runtime;
4. bind a local HTTP server to `0.0.0.0:8080` before waiting for internet connectivity;
5. initialize the ToF camera, pose estimator, and fall detector without making a network request on the inference thread;
6. expose a clean live depth/skeleton/fall-status page at `http://raspberrypi.local:8080/` as soon as the laptop and Pi share the hotspot;
7. keep inference running through Wi-Fi loss/reconnection;
8. reconnect token refresh, settings polling, heartbeat, and alert delivery in a background worker;
9. recover from camera startup delay or stream stalls without requiring login;
10. close the camera, web server, and worker threads cleanly on `systemctl stop`, shutdown, or reboot.

The production/manual command remains:

```bash
python main.py
```

Do not edit `main.py` for this demo task. Do not start `main.py` and `demo.py` simultaneously; both would contend for the same ToF camera.

## 2. Existing repository facts that shape the implementation

- `main.py::run_pose_loop()` currently mixes model initialization, ToF capture, local HighGUI preview, token refresh, heartbeat, cloud-settings polling, and synchronous notification HTTP in one loop.
- `main.py::main()` performs binding/token/cloud work before inference. It can prompt with `input()` when the device key is missing. That makes it unsuitable as an unattended boot command and prevents guaranteed offline-first startup.
- `src/vision/preview.py::DemoPreview.compose()` is already a pure, headless-safe depth/skeleton renderer. It does not call HighGUI unless `open()` or `show()` is called. Reuse `compose()` for browser frames.
- `PREVIEW_ENABLED=true` is for a local OpenCV window and requires `DISPLAY`/`WAYLAND_DISPLAY`. A system service has neither. Set it to `false`; the new web preview is controlled separately.
- `ToFStream.get()` already owns/copies the SDK frame buffers before release, so a snapshot can safely be handed to another thread.
- `FallDetector` already exposes readiness, threshold/source, score metadata, timestamp-aware buffering, and no-decision semantics.
- `NotificationDispatcher` and all current token/settings helpers perform blocking HTTP with 15–30 second timeouts. They must not run on the inference or HTTP-serving thread.
- `pairing/mpeg-streamer.service` is an obsolete camera streamer. Its default HTTP output is likely to use port 8080 and it can own `/dev/video0`; it must not run alongside this demo.
- `pairing/wifi_manager.service`/`wifi_manager.sh` directly manipulates `wpa_supplicant`, `dhcpcd`, `hostapd`, and `dnsmasq`. If the Pi uses NetworkManager for the hotspot profile, enabling that old unit can disrupt reconnection.
- The current test baseline at the repository commit above is `86 passed, 1 skipped`.

## 3. Target architecture

```mermaid
flowchart LR
    systemd["systemd: lumisafe-demo.service"] --> entry["demo.py"]
    entry --> web["Web server :8080"]
    entry --> local["Local inference supervisor"]
    entry --> cloud["Background cloud worker"]

    local --> tof["ToFStream"]
    tof --> pose["PoseEstimator / YOLO v9"]
    pose --> fall["FallDetector / GRU v9"]
    fall --> state["Thread-safe status snapshot"]
    pose --> renderq["Latest-only render slot"]
    fall --> renderq

    renderq --> renderer["Headless DemoPreview.compose + JPEG"]
    renderer --> hub["Latest JPEG frame hub"]
    hub --> web
    state --> web

    fall --> alerts["Bounded alert queue"]
    alerts --> cloud
    cloud --> api["Lumisafe API when reachable"]
    cloud --> state
```

Hard boundaries:

- the inference thread never calls `requests`, DNS, `input()`, HighGUI, `socket.accept()`, JPEG streaming, or a slow browser client;
- the web server never owns or calls the camera/model;
- the cloud worker never blocks frame capture;
- only the inference thread mutates the active pose/fall/cooldown state;
- browser clients consume the latest encoded frame and never create an unbounded frame queue.

## 4. Proposed repository layout

Add:

```text
demo.py
src/app/demo_runtime.py
src/app/demo_cloud.py
src/vision/web_preview.py
src/vision/web/
  index.html
  app.css
  app.js
  favicon.svg
deploy/systemd/lumisafe-demo.service
deploy/avahi/lumisafe-demo.service
tests/test_demo_runtime.py
tests/test_demo_cloud.py
tests/test_web_preview.py
```

Do not add a package manifest, Flask/FastAPI application, Node build, React bundle, database, external CDN, reverse proxy, or separate model process. Python’s standard `http.server.ThreadingHTTPServer`, the existing OpenCV JPEG encoder, and static HTML/CSS/JS are sufficient for one to four demo viewers.

`requirements.txt` should not need a new dependency.

## 5. Demo entry point

`demo.py` must stay thin:

```python
from src.app.demo_runtime import main


if __name__ == "__main__":
    main()
```

`src/app/demo_runtime.py::main()` owns lifecycle and signal handling. It may import stable configuration helpers from `main.py` because importing the module does not execute `main()`; it must not call `main.main()`, `main.run_pose_loop()`, or `main.ensure_binding()`.

Recommended imported helpers/constants:

```text
get_env
parse_bool
parse_float
parse_int
resolve_fall_threshold
ensure_device_id
DEVICE_KEY_FILE
```

This avoids changing `main.py` and preserves its current `.env`/`.settings` resolution, including the settings-first `FALL_THRESHOLD`. The demo-specific runtime still needs its own frozen configuration dataclass because the existing `run_pose_loop()` cannot be used without blocking network operations and HighGUI behavior.

### 5.1 Frozen inference configuration

Add `DemoInferenceConfig` containing every constructor input currently passed to:

- `PoseEstimator`;
- `FallDetector`;
- `ToFStream`;
- `PreviewConfig`;
- notification cooldown;
- the background cloud coordinator.

Load it once before constructing a local inference session. Use the same setting names/defaults as `main.py`. At minimum preserve:

```text
POSE_BACKEND
POSE_MODEL_PATH
POSE_DEVICE
POSE_RANGE_MM
POSE_DETECTION_CONFIDENCE
POSE_CONFIDENCE_THRESHOLD
POSE_MIN_KEYPOINTS
POSE_FILTER_PROFILE
POSE_NO_ROTATE
POSE_USE_ROI and legacy ROI/filter values

FALL_BACKEND
FALL_MODEL_PATH
FALL_MODEL_DEVICE
FALL_WINDOW_SECONDS
FALL_TARGET_FPS
FALL_SEQUENCE_LENGTH
FALL_THRESHOLD and threshold source
FALL_MODEL_MIN_KP
FALL_MODEL_HEATMAP_THRESH
FALL_MODEL_EMA
FALL_MIN_VALID_FRAME_RATIO
FALL_MAX_INTERPOLATION_GAP_SECONDS
FALL_RESET_GAP_SECONDS
FALL_RESET_ABSENCE_SECONDS
FALL_COOLDOWN_SECONDS

API_ENDPOINT
PING_INTERVAL_SECONDS
UPDATE_SETTINGS_INTERVAL_SECONDS
TOKEN_REFRESH_INTERVAL
```

Do not silently change defaults for the demo. Contract tests must set a fixture environment/settings file and prove the model constructor arguments match the current `main.py` behavior.

### 5.2 Web-only configuration

Add these keys to the ignored device `.env`:

```dotenv
# No native HighGUI window is available under a system service.
PREVIEW_ENABLED=false

DEMO_WEB_ENABLED=true
DEMO_WEB_HOST=0.0.0.0
DEMO_WEB_PORT=8080
DEMO_WEB_JPEG_QUALITY=82
DEMO_WEB_MAX_FPS=8
DEMO_WEB_MAX_CLIENTS=4
DEMO_WEB_FRAME_STALE_SECONDS=3
DEMO_WEB_RENDER_QUEUE_SIZE=1
DEMO_CAMERA_STALE_SECONDS=5
DEMO_CAMERA_RETRY_SECONDS=2
DEMO_ALERT_QUEUE_SIZE=8
DEMO_ALERT_MAX_AGE_SECONDS=120
```

Validate all values strictly. `DEMO_WEB_HOST` must remain `0.0.0.0` for this handoff; port must be an integer in `[1024,65535]`; JPEG quality must be in `[40,95]`; FPS and queue/client counts must be positive and bounded. Configuration errors must appear in the journal and exit non-zero so systemd retries.

Use port `8080` unless an installed service that must remain active has a confirmed requirement for it. Prefer disabling the obsolete `mpeg-streamer.service` over changing the advertised demo URL. If 8080 cannot be released, set one fixed fallback—`DEMO_WEB_PORT=8765`—and update every URL, Avahi record, firewall rule, health check, bookmark, and acceptance test together. Do not scan for or silently select a random free port; the operator must always know the exact URL before power-on.

Do not put API secrets or device keys into HTML, JavaScript, `/api/status`, logs, or the service unit.

## 6. Local-first lifecycle

`demo_runtime.main()` must follow this exact order:

1. configure concise timestamped logging to stdout/stderr for journald;
2. install `SIGTERM`, `SIGINT`, and `SIGHUP` handlers that set a shared stop event;
3. acquire a process-local camera ownership lock under `/run/lumisafe-demo/` so a duplicate `demo.py` exits clearly;
4. load `.env` and cached `.settings` from `/home/junyu/h26`;
5. create a thread-safe status store with service state `STARTING`;
6. construct and bind `WebPreviewServer` to `0.0.0.0:8080`;
7. publish a generated “Lumisafe is starting” placeholder JPEG;
8. start the web-server and render/encode threads;
9. load and validate `DemoInferenceConfig`;
10. construct `PoseEstimator` and `FallDetector` before opening the camera;
11. start `DemoCloudCoordinator` in a background thread without waiting for token or network;
12. enter camera-open/retry and inference supervision;
13. on stop, close the ToF stream first, then stop renderer, cloud worker, and HTTP server;
14. release the runtime lock and exit.

If port 8080 cannot bind, fail before opening the camera. If models cannot strictly load, publish/log the error briefly and exit non-zero. If the camera is not ready, keep the HTTP page alive in `CAMERA RECONNECTING` state and retry locally rather than waiting for Wi-Fi or prompting the user.

### 6.1 No interactive paths

The demo entry point must never call the existing pairing flow. Specifically:

- if `.device` is absent, generating a local device ID is acceptable;
- if `.device.key` is absent/empty, set cloud state `UNPAIRED` and continue local inference;
- do not request an OTP;
- do not print an OTP;
- do not call `input()`;
- do not stop the local pipeline because token acquisition failed.

Pair the device before demo day if notifications are required.

### 6.2 Camera recovery

Use an internal retry loop so the browser stays available while the CSI/ToF stack settles during boot:

1. create a new `ToFStream`;
2. call `open()`;
3. if it fails, close defensively, set status `CAMERA_RECONNECTING`, wait with `stop_event.wait(2)`, and retry;
4. after open, set status `WARMING_UP` and start inference;
5. track the monotonic time of the latest valid frame;
6. if no valid frame arrives for `DEMO_CAMERA_STALE_SECONDS`, close/reopen the stream and reset the temporal fall buffer/session;
7. never carry stale pose frames through a camera reconnect.

Do not let systemd and the application both spin at sub-second frequency. Internal camera retry handles device readiness; systemd restart handles fatal process/model/web errors.

## 7. Inference and preview publication

The live processing order remains:

```text
ToF capture
  -> capture epoch + monotonic timestamps
  -> PoseEstimator.process()
  -> FallDetector.add_frame()
  -> FallDetector.detect()
  -> cooldown decision
  -> enqueue notification if eligible
  -> publish latest render/status snapshot
```

Keep notification cooldown semantics unchanged. Enqueuing an alert must be non-blocking; the inference thread calls `put_nowait()` and never performs HTTP.

### 7.1 Latest-only render slot

Add an immutable `RenderSnapshot` containing only the data needed to render one frame:

```text
depth
sensor_confidence
PoseResult
optional FallDetectionResult
PreviewState
captured_monotonic
```

The inference thread publishes to a single latest-value slot under a short lock/condition. A new frame replaces an older unrendered frame. Do not use an unbounded queue and do not wait for the renderer.

The render worker:

1. waits for a newer snapshot;
2. calls `DemoPreview(PreviewConfig(...)).compose(...)` only—never `open()`/`show()`;
3. encodes the 240-by-240 BGR image with `cv2.imencode(".jpg", ..., [IMWRITE_JPEG_QUALITY, 82])`;
4. records render/encode milliseconds;
5. publishes the JPEG to `LatestFrameHub` with an increasing sequence number;
6. caps output at 8 FPS and drops superseded work;
7. reports errors without mutating inference state.

Five consecutive render/encode failures should mark the required web preview unhealthy and terminate the process so systemd can restart it. One disconnected/slow browser is not a renderer failure.

### 7.2 Status schema

`/api/status` returns a whitelist-only JSON object:

```json
{
  "schema_version": 1,
  "service": {
    "state": "RUNNING",
    "started_at": "2026-08-14T09:00:00Z",
    "uptime_seconds": 42.1
  },
  "camera": {
    "state": "STREAMING",
    "last_frame_age_ms": 82
  },
  "stream": {
    "fps": 8.1,
    "frame_sequence": 337,
    "render_ms": 1.8,
    "clients": 1
  },
  "pose": {
    "backend": "yolo_v9",
    "person_present": true,
    "valid_keypoints": 15,
    "detection_confidence": 0.91,
    "inference_ms": 46.2
  },
  "fall": {
    "backend": "gru_v9",
    "state": "MONITORING",
    "score": 0.21,
    "threshold": 0.5,
    "threshold_source": ".settings",
    "readiness": 1.0,
    "valid_frame_ratio": 0.92,
    "cooldown_remaining_seconds": 0,
    "alert_latched": false
  },
  "cloud": {
    "state": "ONLINE",
    "last_success_age_seconds": 4.2,
    "pending_alerts": 0,
    "settings_state": "CURRENT"
  }
}
```

Use `null` for unavailable scores/timings. `NO_DECISION` must not be represented as score zero. Never include API endpoints, bearer tokens, OTP secrets, device keys, environment values, file paths, exception tracebacks, or raw `.settings`.

## 8. Web server and browser interface

### 8.1 HTTP endpoints

Implement only read-only `GET`/`HEAD` routes:

| Route | Response |
|---|---|
| `/` | dashboard HTML |
| `/assets/app.css` | local stylesheet |
| `/assets/app.js` | local browser logic |
| `/favicon.svg` | local icon |
| `/stream.mjpg` | multipart MJPEG stream |
| `/api/status` | current JSON status |
| `/healthz` | HTTP 200 while the process/web server is alive |
| `/readyz` | HTTP 200 only while inference is running and latest frame age is below the stale threshold; otherwise 503 |

Return 404 for unknown paths and 405 for mutations. Do not inherit directory-listing behavior from `SimpleHTTPRequestHandler`. Resolve static assets from `Path(__file__).parent / "web"` and map explicit filenames only; never accept arbitrary filesystem paths.

Use the validated configured port, defaulting to 8080:

```text
ThreadingHTTPServer(("0.0.0.0", config.port), DemoRequestHandler)
daemon_threads = True
allow_reuse_address = True
```

The wildcard socket remains bound when `wlan0` has no address and becomes reachable automatically when Wi-Fi reconnects. The server must fail clearly if the configured port is occupied; it must not fall through to another port.

### 8.2 MJPEG behavior

`/stream.mjpg` must respond with:

```text
Content-Type: multipart/x-mixed-replace; boundary=frame
Cache-Control: no-store, no-cache, must-revalidate
Pragma: no-cache
```

Each part contains `Content-Type: image/jpeg`, `Content-Length`, and the latest JPEG. Each client waits on the frame hub for a sequence newer than the last one sent. A slow client skips frames rather than buffering. Catch `BrokenPipeError`, `ConnectionResetError`, and socket timeouts as normal disconnects.

Limit concurrent MJPEG clients to four. Additional clients receive HTTP 503 with a short JSON/message response. The status and static endpoints remain available.

### 8.3 Security headers

Every response should include appropriate values:

```text
Cache-Control: no-store
X-Content-Type-Options: nosniff
Referrer-Policy: no-referrer
X-Frame-Options: DENY
Content-Security-Policy: default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; connect-src 'self'
```

Override the default server banner with a generic value such as `LumisafeDemo/1`. Do not enable CORS. No authentication/TLS is required by decision, so use this only on the trusted demo hotspot and do not expose port 8080 to the public internet.

### 8.4 Visual design

The page must be self-contained and work with no internet. Do not load Google Fonts, JavaScript packages, analytics, icons, or CSS from a CDN.

Design contract:

- dark navy/charcoal background with restrained cyan accent;
- centered maximum width around 1180 px;
- header with Lumisafe wordmark, `LIVE`/`RECONNECTING` badge, service uptime, and cloud badge;
- primary card containing the square live depth/skeleton stream with rounded corners and subtle border/glow;
- right-side fall card with large state label (`COLLECTING`, `MONITORING`, `FALL`, `NO DECISION`), score, threshold/source, and a horizontal score gauge with threshold marker;
- pose card showing person/no-person, valid keypoints, pose confidence, pose latency, and loop FPS;
- system card showing camera, cloud, pending alerts, and frame age;
- persistent small disclosure: “Local ToF depth visualization — no RGB video stored”;
- green/amber/red state colors always accompanied by text/icons, never color alone;
- responsive layout: two columns on laptop, one column below 760 px;
- system font stack and `prefers-reduced-motion` support;
- no controls that change device state because the interface is unauthenticated.

The browser JavaScript polls `/api/status` every 500 ms, aborts any prior fetch, and displays stale/reconnecting state after two seconds without a valid response. The MJPEG `<img>` gets an `onerror` handler that retries with a cache-busting query after one second. This makes the laptop page recover automatically after hotspot interruption without a manual refresh.

## 9. Background cloud coordinator

Add `src/app/demo_cloud.py::DemoCloudCoordinator`. It is the only component allowed to invoke token, heartbeat, settings, and notification HTTP helpers.

### 9.1 Offline behavior

- Start with state `OFFLINE`/`CONNECTING` and cached `.settings`.
- Read `.device.key` if present; never invoke pairing.
- If no key exists, set `UNPAIRED` and retry file discovery periodically while local inference continues.
- Acquire/refresh the token in the worker.
- Use exponential retry intervals `1, 2, 5, 10, 30` seconds capped at 30; reset after a successful API call.
- Do not use an external ping target to decide connectivity. API success/failure is the cloud state.
- Network loss must not set the local service state to failed.

Existing request helpers may block for up to 30 seconds, but only this worker may call them. Mark the worker as daemon or ensure shutdown never waits longer than the systemd stop timeout.

### 9.2 Alerts

The inference loop submits one alert after its unchanged cooldown check. Use a bounded queue of eight:

- non-blocking insertion;
- no disk persistence for demo alerts;
- when full, discard the oldest unsent item and increment a visible dropped-alert counter;
- expire unsent alerts after 120 seconds so a stale demo event is not delivered long after reconnection;
- send only after a valid token exists;
- update cloud status with last success/failure and pending count;
- never retry an alert indefinitely.

### 9.3 Settings updates

Use cached `.settings` immediately at boot. Poll remote settings only after token acquisition. A network failure keeps the last cached configuration.

For a non-empty dictionary different from the current cached settings:

1. write it atomically using a temporary file in `/home/junyu/h26`, flush, then `os.replace()` onto `.settings`;
2. set a `restart_requested` event;
3. let the inference supervisor finish the current iteration, close camera/web resources cleanly, and exit with a documented restart reason;
4. rely on `Restart=always` to rebuild from the new settings;
5. let browser JavaScript reconnect automatically after the short service restart.

Do not upload cached settings merely because a fetch failed. Do not overwrite `.settings` with an empty/invalid response. Validate that the response is a JSON object before replacement.

This controlled restart is acceptable for a real settings change. Wi-Fi loss/reconnection alone must not restart the service or inference process.

## 10. Systemd service

Create `deploy/systemd/lumisafe-demo.service` exactly as the reviewed installation source:

```ini
[Unit]
Description=Lumisafe unattended inference and web demo
After=local-fs.target avahi-daemon.service
Wants=avahi-daemon.service
StartLimitIntervalSec=0

[Service]
Type=simple
User=junyu
Group=junyu
WorkingDirectory=/home/junyu/h26
Environment=HOME=/home/junyu
Environment=PYTHONUNBUFFERED=1
RuntimeDirectory=lumisafe-demo
RuntimeDirectoryMode=0750
ExecStart=/usr/bin/python3 -u /home/junyu/h26/demo.py
Restart=always
RestartSec=3
KillSignal=SIGINT
TimeoutStopSec=20
UMask=0077
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

Do not add `network-online.target`, a shell loop waiting for an IP, `ExecStartPre=ping`, browser launch, graphical target, autologin, or a user service. `multi-user.target` and a system unit are what make this run without login. `After=avahi-daemon.service` orders process startup only; it does not wait for Wi-Fi or internet.

The `junyu` account’s existing supplementary groups are inherited by the service. Before installation, verify the same user that can run the camera manually belongs to the necessary groups (commonly `video`, `i2c`, `gpio`, and/or `render` on the specific image). Do not add nonexistent groups to the unit.

Application signal handling must convert systemd’s `SIGINT` into the shared stop event, close the ToF stream, and exit. `systemctl stop` does not trigger `Restart=always`; unexpected exit and settings-requested exit do.

## 11. mDNS and exact URL

The prompt already shows hostname `raspberrypi`; verify rather than changing it blindly:

```bash
hostnamectl --static
```

Expected:

```text
raspberrypi
```

Install/enable Avahi before demo day and verify it starts at boot:

```bash
sudo systemctl enable --now avahi-daemon.service
systemctl is-enabled avahi-daemon.service
systemctl is-active avahi-daemon.service
```

If the package/unit is missing, install `avahi-daemon` while internet is available, then run the commands above.

Optionally add `deploy/avahi/lumisafe-demo.service`:

```xml
<?xml version="1.0" standalone="no"?>
<!DOCTYPE service-group SYSTEM "avahi-service.dtd">
<service-group>
  <name replace-wildcards="yes">Lumisafe Demo on %h</name>
  <service>
    <type>_http._tcp</type>
    <port>8080</port>
    <txt-record>path=/</txt-record>
  </service>
</service-group>
```

Avahi already publishes the `raspberrypi.local` host record; this additional record advertises a browsable HTTP service.

Hotspot requirements:

- laptop and Pi must join the same hotspot/LAN;
- the hotspot must allow client-to-client traffic and multicast/mDNS;
- a phone/hotspot setting that isolates wireless clients will prevent both `.local` and direct HTTP access even though the Pi has internet;
- if `.local` resolution is temporarily unavailable, direct `http://<pi-ip>:8080/` is a diagnostic fallback, not the advertised demo URL.

## 12. Resolve existing service conflicts

Before enabling the new unit, audit installed units:

```bash
systemctl list-unit-files | grep -E 'lumisafe|mpeg-streamer|wifi_manager'
sudo ss -ltnp 'sport = :8080'
sudo fuser -v /dev/video0
```

If installed, disable the obsolete MJPEG service because it may claim port 8080 and the camera:

```bash
sudo systemctl disable --now mpeg-streamer.service
```

Re-run `ss` after disabling it. Use fallback port 8765 only if another required service still owns 8080; record that decision in `.env` and the Avahi service file before the reboot rehearsal.

If NetworkManager owns Wi-Fi and the hotspot profile is configured there, disable the repository’s old custom Wi-Fi manager so it cannot kill the supplicant or switch to AP mode:

```bash
systemctl is-active NetworkManager.service
sudo systemctl disable --now wifi_manager.service
```

Do not delete either old unit during tomorrow’s preparation; disabling is reversible. If the Pi intentionally depends on the custom manager rather than NetworkManager, resolve that choice before installing this service—never run both managers against `wlan0`.

Disable any other boot unit that launches `python main.py` or opens the same ToF camera. Exactly one service owns inference.

## 13. Security and privacy boundary

The accepted demo design is unauthenticated HTTP bound to all interfaces. Compensating limits are mandatory:

- use only a trusted personal hotspot;
- expose read-only GET/HEAD routes; no shutdown, settings, shell, file, camera-control, or threshold-control endpoint;
- no RGB capture; display only the ToF-derived depth/skeleton frame;
- no frame recording or browser upload;
- no directory listing or arbitrary static-file route;
- no tokens, device IDs/keys, endpoints, stack traces, settings, environment, or host filesystem details in browser responses;
- `Cache-Control: no-store` on page, JSON, and stream;
- no analytics or external assets;
- close/disable the service after the demo if the Pi will later join an untrusted network.

If a firewall is active, allow only the configured demo TCP port (8080 by default, 8765 only for the documented fallback) on the trusted hotspot interface/subnet. Do not blindly disable the firewall.

Keep these local files restricted and owned by `junyu`:

```text
/home/junyu/h26/.env
/home/junyu/h26/.device.key
/home/junyu/h26/.settings
```

Do not put secrets in the systemd unit.

## 14. Test plan

### 14.1 Unit tests

`tests/test_web_preview.py`:

1. explicit routes serve correct content types and unknown/traversal paths return 404;
2. POST/PUT/DELETE return 405;
3. every response has no-store and security headers;
4. HTML/CSS/JS contain no external URL dependencies;
5. `/api/status` serializes only whitelisted fields and handles `None` score/no-decision;
6. `/healthz` stays 200 during camera reconnect while `/readyz` is 503;
7. `/readyz` becomes 200 only with a fresh encoded frame and running inference;
8. MJPEG parts have correct boundary, type, length, and JPEG bytes;
9. slow clients skip frames; the hub remains bounded;
10. fifth client gets 503 when max clients is four;
11. disconnects do not kill the server;
12. browser reconnect script retries both JSON and stream.

`tests/test_demo_runtime.py`:

1. web bind happens before model/camera initialization;
2. `main.main()`, `run_pose_loop()`, `ensure_binding()`, and `input()` are never called;
3. config produces the same pose/fall constructor values as current runtime fixtures;
4. `PREVIEW_ENABLED=false` and no `DISPLAY` still allow headless composition/JPEG;
5. inference publishes latest snapshots without waiting for render/browser;
6. camera-open failure retries while web remains healthy;
7. a five-second frame stall closes/reopens camera and clears the fall window;
8. notification enqueue is non-blocking and cooldown remains unchanged;
9. SIGINT/SIGTERM closes stream/server/workers exactly once;
10. duplicate runtime lock fails before camera open;
11. a fatal web bind/model error exits non-zero for systemd restart;
12. a settings-restart event exits only after cleanup.

`tests/test_demo_cloud.py`:

1. no network/token at startup does not block or stop local inference;
2. missing device key becomes `UNPAIRED` without OTP/input;
3. retries are bounded/backed off;
4. alert queue is bounded, expires stale events, and updates dropped count;
5. settings fetch failure preserves cached `.settings`;
6. empty/non-object settings response is ignored;
7. changed valid settings are written atomically and request controlled restart;
8. unchanged settings do not restart;
9. cloud status never exposes credentials.

### 14.2 Integration tests

- Simulate a 30-second blocking request in the cloud worker and prove inference continues at its configured cadence.
- Open two MJPEG clients plus repeated status polling and confirm no growth in queued frames/memory.
- Disconnect/reconnect the browser client and confirm automatic stream recovery.
- Force camera open failure twice, then success; web must show reconnecting and recover without process restart.
- Make port 8080 busy; service must fail before camera ownership.
- Run `systemd-analyze verify deploy/systemd/lumisafe-demo.service` on the Pi.
- Run the complete repository suite with `/usr/bin/python3 -m pytest -q` if pytest is installed for that interpreter.

### 14.3 UI review

Review the browser at approximately 1440×900 and a narrow/mobile viewport. Confirm readable state hierarchy, no clipped labels, correct fall colors/text, a visible stale/offline state, and no external network request in browser developer tools. The page must remain useful when the Lumisafe API is unreachable.

## 15. Installation runbook

Run these steps before demo day while the device is physically available.

### 15.1 Preflight the mandated interpreter

From `/home/junyu/h26`:

```bash
/usr/bin/python3 --version
/usr/bin/python3 -c 'import ArducamDepthCamera, cv2, numpy, torch, torchvision, ultralytics, dotenv, requests, rich; print("runtime imports OK")'
/usr/bin/python3 -m pytest -q
```

Do not let systemd use a different Python from the one that passed this preflight. If imports fail, install/fix dependencies for `/usr/bin/python3` using the Pi’s established deployment method before enabling boot startup; do not silently substitute a virtual environment after the unit is reviewed.

Verify assets and local configuration without printing secrets:

```bash
test -r /home/junyu/h26/.env
test -r /home/junyu/h26/.settings
test -r /home/junyu/h26/models/pose/v9_fp32.pt
test -r /home/junyu/h26/models/fall/gru_v9_local.pt
stat -c '%U %G %a %n' /home/junyu/h26/.env /home/junyu/h26/.device.key /home/junyu/h26/.settings
```

Confirm user camera access/groups with `id junyu` and the same manual camera preflight already used by the project.

### 15.2 Install service definitions

After implementation/tests pass:

```bash
sudo install -m 0644 /home/junyu/h26/deploy/systemd/lumisafe-demo.service /etc/systemd/system/lumisafe-demo.service
sudo install -m 0644 /home/junyu/h26/deploy/avahi/lumisafe-demo.service /etc/avahi/services/lumisafe-demo.service
sudo systemctl daemon-reload
sudo systemctl enable --now avahi-daemon.service
sudo systemctl enable --now lumisafe-demo.service
```

Verify locally:

```bash
systemctl is-enabled lumisafe-demo.service
systemctl is-active lumisafe-demo.service
systemctl status --no-pager lumisafe-demo.service
journalctl -u lumisafe-demo.service -n 100 --no-pager
curl --fail http://127.0.0.1:8080/healthz
curl --fail http://127.0.0.1:8080/api/status | /usr/bin/python3 -m json.tool
curl --fail http://127.0.0.1:8080/readyz
```

From the laptop on the same hotspot:

```text
http://raspberrypi.local:8080/
```

### 15.3 Prove unattended boot

1. Enable the service and shut down cleanly.
2. Disconnect keyboard/monitor if they are not part of the demo.
3. Power-cycle the Pi.
4. Do not SSH or log in.
5. Join the laptop to the same hotspot.
6. Open `http://raspberrypi.local:8080/`.
7. Confirm the page transitions from starting/reconnecting to collecting/monitoring.
8. After access is confirmed, inspect `journalctl -b -u lumisafe-demo.service` and verify the service started during boot before any login.

`loginctl enable-linger` is not required because this is a system service, not a user service.

### 15.4 Prove network independence

With inference running:

1. note the service `MainPID` and service uptime;
2. disable the hotspot for at least one minute;
3. verify locally later from the journal that pose/fall FPS continued and cloud state became offline;
4. re-enable the hotspot and let Pi/laptop reconnect;
5. reopen or observe the existing browser page reconnect automatically;
6. verify the `MainPID` and service start time did not change merely because Wi-Fi dropped;
7. verify cloud status eventually returns online without restarting inference.

Also test boot with the hotspot initially off. Power on the Pi, wait long enough for models/camera to start, then enable the hotspot. The URL should become reachable with an already-running local service.

## 16. Demo-day operator checklist

The evening before:

- power-cycle once with no login and confirm the URL;
- confirm hotspot auto-connect and client-to-client/mDNS behavior;
- confirm `mpeg-streamer.service` and any competing inference unit are disabled;
- confirm only one Wi-Fi manager controls `wlan0`;
- confirm `.settings` has the intended `FALL_THRESHOLD` and `.env` points to the correct model files;
- run a 30-minute preview/inference soak with the laptop connected;
- test fast sitting, bending, crouching, intentional lying, no-person, partial body, and the supervised fall protocol;
- check CPU temperature/throttling and sustained ≥8 FPS;
- charge/power the Pi and hotspot equipment;
- bookmark `http://raspberrypi.local:8080/` on the laptop.

At the venue:

1. enable the hotspot;
2. power the Pi;
3. join the laptop to the hotspot;
4. open the bookmarked URL—no SSH/login/terminal command;
5. wait for `CAMERA STREAMING`, pose backend `yolo_v9`, fall backend `gru_v9`, and `MONITORING`;
6. demonstrate normal activities first;
7. perform only the rehearsed, supervised fall sequence with proper protection;
8. if cloud is offline, continue the local demo and explain the cloud badge; do not restart inference solely for internet loss.

## 17. Failure handling and rollback

| Symptom | Likely cause | Recovery |
|---|---|---|
| URL never opens, service inactive | Python import/model/config error | Read `journalctl -b -u lumisafe-demo.service`; fix preflight, do not enable native preview |
| Service active, URL fails locally | port bind/web thread failure | Check `ss` and disable old MJPEG streamer |
| `127.0.0.1:8080` works, `.local` fails | Avahi/hostname/hotspot multicast isolation | Verify hostname/Avahi; test direct Pi IP and hotspot client isolation |
| Page loads but says camera reconnecting | camera permissions, delayed driver, or competing owner | Check groups and `fuser`; stop competing camera unit; internal retry should recover |
| Service restarts repeatedly | fatal model/web/config error | Inspect first exception in current-boot journal; verify exact artifacts/settings |
| Cloud stays offline | hotspot has LAN but no internet/API/token | Local inference is expected to continue; verify device key/API separately |
| Browser freezes after Wi-Fi cycle | client retry bug or mDNS delay | UI must retry stream/status; test direct IP to isolate mDNS |
| HighGUI/DISPLAY error | `PREVIEW_ENABLED=true` leaked into system service | Set native preview false; web renderer calls only `compose()` |

Emergency rollback:

```bash
sudo systemctl disable --now lumisafe-demo.service
```

This does not delete files or credentials. Manual `python main.py` remains available afterward. Re-enable only after the failing condition is understood:

```bash
sudo systemctl enable --now lumisafe-demo.service
```

## 18. Definition of done

- `/usr/bin/python3 -u /home/junyu/h26/demo.py` is the only boot-owned inference process.
- `main.py` is unchanged and still works manually.
- The system-level unit is enabled for `multi-user.target` and starts without login/autologin.
- The unit has no network-online dependency or connectivity wait command.
- Web/status starts before network/cloud work and binds `0.0.0.0:8080`.
- `http://raspberrypi.local:8080/` works from the laptop on the hotspot.
- The page is polished, responsive, entirely local, read-only, and contains no secrets/external assets.
- Live MJPEG shows ToF depth plus the aligned COCO17 pose/bbox and current fall state.
- No-decision, collecting, monitoring, fall, cooldown, camera reconnect, and cloud-offline states are distinct.
- Slow/disconnected browsers cannot block inference or grow memory.
- Token/settings/heartbeat/notifications run only in the background worker.
- Missing network or device key never invokes pairing/input and never blocks local inference.
- Wi-Fi loss/reconnection does not restart or pause the local inference service.
- Camera startup delay/stall recovers while the web status remains available.
- Avahi and hostname provide the requested `.local` URL.
- Old camera/port and conflicting Wi-Fi services are disabled or explicitly reconciled.
- Tests, dependency/model preflight, unattended reboot, offline boot, reconnection, 30-minute soak, and supervised demo rehearsal all pass before transport.
