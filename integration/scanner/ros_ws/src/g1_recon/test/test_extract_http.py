"""V4-G: HTTP end-to-end tests of the sub-region extraction endpoints.

/extract accepts a map-frame polygon (offline workflow, no ROS frame
needed) or an image rect (live session, same gesture as /zone). It must
refuse to extract from a failed/unknown/modified reconstruction, never
touch the source, and serve the extraction back with sha256 verification.
"""

import hashlib
import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from g1_recon.recon_result import write_result

# reuse the exact UI spawn harness of the existing HTTP tests (pytest's
# prepend import mode puts the test dir on sys.path)
from test_operator_ui_http import (
    _spawn_ui,
    _ui_config_for_port,
    _wait_http_ready,
)


def _write_real_mesh(directory, name="zone_context.ply"):
    """Two-box scene mesh (big red box + small blue cube) as a real PLY."""
    import open3d as o3d

    def box(center, half, color):
        m = o3d.geometry.TriangleMesh.create_box(
            width=2 * half, height=2 * half, depth=2 * half)
        m.translate((center[0] - half, center[1] - half, center[2] - half))
        m.paint_uniform_color(color)
        return m

    mesh = box((0.0, 0.0, 0.1), 0.2, (0.8, 0.1, 0.1)) + \
        box((0.4, 0.4, 0.05), 0.05, (0.1, 0.1, 0.8))
    mesh.compute_vertex_normals()
    path = directory / name
    o3d.io.write_triangle_mesh(str(path), mesh)
    return path


@pytest.fixture()
def extraction_env(tmp_path):
    """A finished zone run (real PLY) + the UI server on an isolated base."""
    base_dir = tmp_path / "recon"
    base_dir.mkdir()
    run = base_dir / "zone_20261127_232140"
    run.mkdir()
    ply = _write_real_mesh(run)
    write_result(run, "zone", primary_path=ply, source="trial")
    previous_base = os.environ.get("G1_RECONSTRUCTIONS_BASE")
    os.environ["G1_RECONSTRUCTIONS_BASE"] = str(base_dir)
    yield {"base": base_dir, "run": run, "ply": ply}
    if previous_base is None:
        os.environ.pop("G1_RECONSTRUCTIONS_BASE", None)
    else:
        os.environ["G1_RECONSTRUCTIONS_BASE"] = previous_base


def _start_ui(tmp_path, port):
    proc = _spawn_ui(_ui_config_for_port(tmp_path, port))
    _wait_http_ready(proc, port)
    return proc, f"http://127.0.0.1:{port}"


def _stop(proc):
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()


def test_extract_by_polygon_http_end_to_end(extraction_env, tmp_path):
    proc, base_url = _start_ui(tmp_path, 8211)
    try:
        source_sha = hashlib.sha256(
            extraction_env["ply"].read_bytes()).hexdigest()
        # 1) extraction by map polygon (offline, no ROS frame)
        request = urllib.request.Request(
            base_url + "/extract", method="POST",
            headers={"Content-Type": "application/json"},
            data=json.dumps({
                "polygon": [[-0.1, -0.1], [0.3, -0.1],
                            [0.3, 0.3], [-0.1, 0.3]],
                "mode": "centroid", "margin_m": 0.02}).encode())
        with urllib.request.urlopen(request, timeout=60) as response:
            manifest = json.loads(response.read())
        assert manifest["selection_id"].startswith("extract_")
        assert manifest["source"]["run_id"] == "zone_20261127_232140"
        assert manifest["source"]["sha256"] == source_sha
        assert manifest["selection"]["margin_m"] == 0.02
        assert manifest["stats_after"]["triangles"] > 0
        # source untouched
        assert hashlib.sha256(
            extraction_env["ply"].read_bytes()).hexdigest() == source_sha

        # 2) listed in /extractions
        with urllib.request.urlopen(base_url + "/extractions",
                                    timeout=10) as response:
            listing = json.loads(response.read())
        assert listing["run_id"] == "zone_20261127_232140"
        ids = [e["selection_id"] for e in listing["extractions"]]
        assert manifest["selection_id"] in ids

        # 3) downloaded back, sha256 verified
        with urllib.request.urlopen(
                base_url + manifest["download"], timeout=30) as response:
            data = response.read()
            assert response.headers["X-Selection-Id"] == \
                manifest["selection_id"]
        assert hashlib.sha256(data).hexdigest() == \
            manifest["output"]["sha256"]

        # 4) unknown selection -> explicit 404
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(
                base_url + "/mesh/extract?run=zone_20261127_232140"
                "&selection_id=nope", timeout=10)
        assert excinfo.value.code == 404
    finally:
        _stop(proc)


def test_extract_refuses_failed_and_unknown_runs(extraction_env, tmp_path):
    # a failed run as the latest -> refusal, no silent fallback
    write_result(extraction_env["base"] / "zone_failed_1", "zone",
                 success=False, error="zone_reconstruct exit 1")
    proc, base_url = _start_ui(tmp_path, 8212)
    try:
        request = urllib.request.Request(
            base_url + "/extract", method="POST",
            headers={"Content-Type": "application/json"},
            data=json.dumps({
                "polygon": [[-0.1, -0.1], [0.3, -0.1], [0.3, 0.3]]}).encode())
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(request, timeout=30)
        assert excinfo.value.code == 400
        payload = json.loads(excinfo.value.read())
        assert "échoué" in payload["error"] or "failed" in payload["error"]

        # explicit failed run_id -> refusal too
        request = urllib.request.Request(
            base_url + "/extract", method="POST",
            headers={"Content-Type": "application/json"},
            data=json.dumps({"run_id": "zone_failed_1",
                             "polygon": [[0, 0], [1, 0], [1, 1]]}).encode())
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(request, timeout=30)
        assert excinfo.value.code == 400

        # unknown run_id -> explicit 400
        request = urllib.request.Request(
            base_url + "/extract", method="POST",
            headers={"Content-Type": "application/json"},
            data=json.dumps({"run_id": "zone_ghost",
                             "polygon": [[0, 0], [1, 0], [1, 1]]}).encode())
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(request, timeout=30)
        assert excinfo.value.code == 400
    finally:
        _stop(proc)


def test_extract_refuses_modified_source(extraction_env, tmp_path):
    """The primary mesh no longer matches the manifest sha256: refuse."""
    extraction_env["ply"].write_bytes(b"tampered")
    proc, base_url = _start_ui(tmp_path, 8213)
    try:
        request = urllib.request.Request(
            base_url + "/extract", method="POST",
            headers={"Content-Type": "application/json"},
            data=json.dumps({
                "polygon": [[-0.1, -0.1], [0.3, -0.1], [0.3, 0.3]]}).encode())
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(request, timeout=30)
        assert excinfo.value.code == 400
        payload = json.loads(excinfo.value.read())
        assert "sha256" in payload["error"]
    finally:
        _stop(proc)


def test_extract_empty_selection_clear_error(extraction_env, tmp_path):
    proc, base_url = _start_ui(tmp_path, 8214)
    try:
        request = urllib.request.Request(
            base_url + "/extract", method="POST",
            headers={"Content-Type": "application/json"},
            data=json.dumps({
                "polygon": [[10.0, 10.0], [11.0, 10.0], [11.0, 11.0],
                            [10.0, 11.0]]}).encode())
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(request, timeout=30)
        assert excinfo.value.code == 400
        payload = json.loads(excinfo.value.read())
        assert "EMPTY" in payload["error"]
    finally:
        _stop(proc)
