from __future__ import annotations

from http.client import HTTPConnection
import socket

import pytest

from src.vision.web_preview import LatestFrameHub, StatusStore, WebPreviewConfig, WebPreviewServer


def _port() -> int:
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
    except PermissionError:
        pytest.skip("sandbox does not permit loopback listener tests")
    value = int(sock.getsockname()[1])
    sock.close()
    return value


def test_explicit_web_routes_headers_and_readiness():
    status = StatusStore()
    hub = LatestFrameHub()
    server = WebPreviewServer(WebPreviewConfig(port=_port()), status, hub)
    server.start()
    try:
        host, port = server.address
        connection = HTTPConnection("127.0.0.1", port, timeout=2)
        connection.request("GET", "/")
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("Content-Type") == "text/html; charset=utf-8"
        assert response.getheader("Cache-Control") == "no-store"
        assert response.getheader("Content-Security-Policy")
        assert b"Lumisafe" in response.read()

        connection.request("POST", "/api/status")
        mutation = connection.getresponse()
        assert mutation.status == 405
        mutation.read()
        connection.request("GET", "/does-not-exist")
        missing = connection.getresponse()
        assert missing.status == 404
        missing.read()
        connection.request("GET", "/readyz")
        not_ready = connection.getresponse()
        assert not_ready.status == 503
        not_ready.read()

        status.set_service_state("RUNNING")
        hub.publish(b"\xff\xd8test-jpeg\xff\xd9")
        connection.request("GET", "/readyz")
        ready = connection.getresponse()
        assert ready.status == 200
        ready.read()
        connection.close()
    finally:
        server.close()


def test_status_uses_null_for_no_decision_score():
    status = StatusStore()
    status.update_fall(score=0.8)
    status.update_fall(score=None, state="NO_DECISION")
    payload = status.snapshot()
    assert payload["fall"]["state"] == "NO_DECISION"
    assert payload["fall"]["score"] is None


def test_mjpeg_serves_latest_jpeg_part():
    status = StatusStore()
    hub = LatestFrameHub()
    server = WebPreviewServer(WebPreviewConfig(port=_port()), status, hub)
    server.start()
    try:
        hub.publish(b"\xff\xd8test-jpeg\xff\xd9")
        _, port = server.address
        connection = HTTPConnection("127.0.0.1", port, timeout=2)
        connection.request("GET", "/stream.mjpg")
        response = connection.getresponse()
        assert response.status == 200
        assert response.getheader("Content-Type") == "multipart/x-mixed-replace; boundary=frame"
        boundary = response.fp.readline()
        content_type = response.fp.readline()
        length_line = response.fp.readline()
        response.fp.readline()
        body = response.fp.read(int(length_line.split(b":", 1)[1]))
        assert boundary == b"--frame\r\n"
        assert content_type == b"Content-Type: image/jpeg\r\n"
        assert body == b"\xff\xd8test-jpeg\xff\xd9"
        connection.close()
    finally:
        server.close()
