(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const text = (id, value) => { $(id).textContent = value == null ? "—" : value; };
  const number = (value, digits = 1) => Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "—";
  let activeRequest = null;
  let lastSuccess = 0;
  let retryTimer = null;
  const stream = $("stream");
  function badge(id, label, tone) { const node = $(id); node.textContent = label; node.className = `badge ${tone}`; }
  function label(id, label, tone) { const node = $(id); node.textContent = label; node.className = `label ${tone}`; }
  function restartStream() { clearTimeout(retryTimer); retryTimer = setTimeout(() => { stream.src = `/stream.mjpg?retry=${Date.now()}`; }, 1000); }
  stream.addEventListener("error", restartStream);
  function render(data) {
    const service = data.service || {}, camera = data.camera || {}, streamInfo = data.stream || {}, pose = data.pose || {}, fall = data.fall || {}, cloud = data.cloud || {};
    const running = service.state === "RUNNING";
    badge("service-badge", `● ${service.state || "STARTING"}`, running ? "healthy" : "pending");
    text("uptime", `Uptime ${number(service.uptime_seconds, 1)}s`);
    badge("cloud-badge", `Cloud ${cloud.state || "OFFLINE"}`, cloud.state === "ONLINE" ? "healthy" : cloud.state === "UNPAIRED" ? "pending" : "danger");
    label("camera-state", `CAMERA ${camera.state || "STARTING"}`, camera.state === "STREAMING" ? "healthy" : "pending");
    const fallState = fall.state || "COLLECTING";
    const fallTone = fallState === "FALL" ? "danger" : fallState === "MONITORING" ? "healthy" : fallState === "NO_DECISION" ? "pending" : "info";
    label("fall-badge", fallState, fallTone); const state = $("fall-state"); state.textContent = fallState; state.className = `fall-state ${fallState.toLowerCase().replace("_", "-")}`;
    text("fall-score", number(fall.score, 3)); text("fall-threshold", number(fall.threshold, 3)); text("threshold-source", fall.threshold_source ? `(${fall.threshold_source})` : "");
    $("score-fill").style.width = `${Math.max(0, Math.min(100, Number(fall.score) * 100 || 0))}%`; $("threshold-marker").style.left = `${Math.max(0, Math.min(100, Number(fall.threshold) * 100 || 50))}%`;
    text("readiness", Number.isFinite(Number(fall.readiness)) ? `${Math.round(Number(fall.readiness) * 100)}%` : "—"); text("valid-ratio", number(fall.valid_frame_ratio, 2)); text("cooldown", Number(fall.cooldown_remaining_seconds) > 0 ? `${number(fall.cooldown_remaining_seconds, 0)}s` : "None");
    label("person-state", pose.person_present ? "PERSON PRESENT" : "NO PERSON", pose.person_present ? "healthy" : "pending"); text("keypoints", pose.valid_keypoints); text("pose-confidence", number(pose.detection_confidence, 2)); text("pose-latency", Number.isFinite(Number(pose.inference_ms)) ? `${number(pose.inference_ms)} ms` : "—"); text("loop-fps", number(streamInfo.fps));
    text("system-camera", camera.state); text("frame-age", Number.isFinite(Number(camera.last_frame_age_ms)) ? `${number(camera.last_frame_age_ms, 0)} ms` : "—"); text("system-cloud", cloud.state); text("pending-alerts", Number(cloud.dropped_alerts) ? `${cloud.pending_alerts} / ${cloud.dropped_alerts} dropped` : cloud.pending_alerts); label("ready-state", running ? "LOCAL RUNNING" : "RECONNECTING", running ? "healthy" : "pending");
  }
  async function poll() {
    if (activeRequest) activeRequest.abort();
    activeRequest = new AbortController();
    try { const response = await fetch("/api/status", { cache: "no-store", signal: activeRequest.signal }); if (!response.ok) throw new Error("status unavailable"); render(await response.json()); lastSuccess = Date.now(); }
    catch (error) { if (error.name !== "AbortError" && Date.now() - lastSuccess > 2000) { badge("service-badge", "● RECONNECTING", "pending"); label("ready-state", "RECONNECTING", "pending"); } }
    finally { activeRequest = null; }
  }
  poll(); window.setInterval(poll, 500);
})();
