#!/usr/bin/env python3
"""Strict host-side probes for the G1 Scanner operator HTTP service."""
import argparse
import json
import sys
from urllib.request import urlopen


def check_status(base_url):
    with urlopen(base_url + "/status", timeout=5) as response:
        if response.status != 200:
            raise RuntimeError(f"/status returned HTTP {response.status}")
        if response.headers.get_content_type() != "application/json":
            raise RuntimeError(
                f"/status Content-Type is "
                f"{response.headers.get_content_type()!r}, expected application/json")
        status = json.load(response)
    if not isinstance(status, dict):
        raise RuntimeError("/status JSON body is not an object")
    return status


def check_camera(base_url):
    status = check_status(base_url)
    camera = status.get("camera")
    if not isinstance(camera, dict) or camera.get("live") is not True:
        raise RuntimeError(f"camera is not live: {camera!r}")
    if camera.get("stamp_ns") is None or status.get("displayed_stamp_ns") is None:
        raise RuntimeError("no complete displayed RGB-D/TF frame")
    if any(not isinstance(status.get(key), int) or status[key] <= 0
           for key in ("width", "height")):
        raise RuntimeError("camera image dimensions are missing")


def check_mjpeg(base_url):
    with urlopen(base_url + "/stream.mjpeg", timeout=8) as response:
        if response.status != 200:
            raise RuntimeError(f"/stream.mjpeg returned HTTP {response.status}")
        if response.headers.get_content_type() != "multipart/x-mixed-replace":
            raise RuntimeError(
                f"/stream.mjpeg Content-Type is "
                f"{response.headers.get_content_type()!r}")
        boundary = response.headers.get_param("boundary")
        if not boundary:
            raise RuntimeError("/stream.mjpeg has no multipart boundary")
        expected_boundary = ("--" + boundary).encode()
        if response.readline().strip() != expected_boundary:
            raise RuntimeError("MJPEG stream did not begin with its boundary")

        headers = {}
        while True:
            line = response.readline()
            if line in (b"\r\n", b"\n"):
                break
            if not line:
                raise RuntimeError("MJPEG ended before frame headers completed")
            if b":" in line:
                name, value = line.split(b":", 1)
                headers[name.strip().lower()] = value.strip()

        if headers.get(b"content-type") != b"image/jpeg":
            raise RuntimeError("MJPEG part is not labeled image/jpeg")
        try:
            length = int(headers[b"content-length"])
        except (KeyError, ValueError) as error:
            raise RuntimeError("MJPEG part has an invalid Content-Length") from error
        frame = response.read(length)
        if len(frame) != length or not frame.startswith(b"\xff\xd8") \
                or not frame.endswith(b"\xff\xd9"):
            raise RuntimeError("MJPEG part is not a complete JPEG image")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=("status", "camera", "mjpeg"))
    parser.add_argument("--url", default="http://127.0.0.1:8090")
    args = parser.parse_args()

    checks = {
        "status": check_status,
        "camera": check_camera,
        "mjpeg": check_mjpeg,
    }
    checks[args.check](args.url.rstrip("/"))
    print(f"{args.check}: OK")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"HTTP probe failed: {error}", file=sys.stderr)
        sys.exit(1)
