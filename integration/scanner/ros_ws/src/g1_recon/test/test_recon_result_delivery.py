"""EXPORT-FIX P0: manifest-based mesh delivery (no stale box_model.ply).

Covers the operator complaint: after a zone reconstruction the download
button served the newest *object* box_model.ply by mtime, and after a
failed reconstruction it kept silently serving the previous mesh.
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from g1_recon import recon_result as rr  # noqa: E402
from g1_recon import operator_ui  # noqa: E402


@pytest.fixture()
def recon_base(tmp_path, monkeypatch):
    base = tmp_path / "reconstructions"
    base.mkdir()
    monkeypatch.setattr(rr, "RECONSTRUCTIONS_BASE", str(base))
    yield base


def _object_run(base, run_id, mesh_bytes=b"mesh-old"):
    run_dir = base / run_id
    run_dir.mkdir()
    ply = run_dir / "box_model.ply"
    ply.write_bytes(mesh_bytes)
    rr.write_result(run_dir, "object", primary_path=ply, source="trial")
    return ply


def _zone_run(base, run_id, context_bytes=b"zone-context",
              detail_bytes=None):
    run_dir = base / run_id
    run_dir.mkdir()
    context = run_dir / "zone_context.ply"
    context.write_bytes(context_bytes)
    extras = []
    if detail_bytes is not None:
        detail = run_dir / "zone_detail.ply"
        detail.write_bytes(detail_bytes)
        extras = [detail]
    rr.write_result(run_dir, "zone", primary_path=context, extras=extras,
                    source="ui_session")
    return context


def test_zone_result_becomes_the_served_mesh(recon_base):
    _object_run(recon_base, "20261126_185622_tf")
    context = _zone_run(recon_base, "zone_20261126_210117")
    served = operator_ui.latest_mesh_path()
    assert served == context


def test_no_manifest_old_runs_are_never_served(recon_base):
    # Pre-EXPORT-FIX layout: a box_model.ply with NO manifest.
    stale = recon_base / "20261126_185622_tf"
    stale.mkdir()
    (stale / "box_model.ply").write_bytes(b"stale")
    assert operator_ui.latest_mesh_path() is None
    assert rr.latest_result() is None
    assert rr.delivery_error(None) is not None


def test_failed_reconstruction_is_not_silently_replaced(recon_base):
    _object_run(recon_base, "20261126_185622_tf")
    failed = recon_base / "failed_zone_20261126_220000"
    failed.mkdir()
    rr.write_result(failed, "zone", success=False, source="ui_session",
                    error="zone_reconstruct exit 1")
    # newest = failure: nothing is served, and the reason is explicit
    assert operator_ui.latest_mesh_path() is None
    result = rr.latest_result()
    assert result["success"] is False
    assert "FAILED" in rr.delivery_error(result)
    # a later successful run is served again
    context = _zone_run(recon_base, "zone_20261126_230000")
    assert operator_ui.latest_mesh_path() == context


def test_sha256_mismatch_is_detected(recon_base):
    context = _zone_run(recon_base, "zone_20261126_210117",
                        context_bytes=b"zone-context")
    result = rr.latest_result()
    assert rr.verify_result(result) is True
    context.write_bytes(b"tampered")
    assert rr.verify_result(result) is False
    reason = rr.delivery_error(result)
    assert "sha256 mismatch" in reason
    assert operator_ui.latest_mesh_path() is None


def test_missing_file_is_detected(recon_base):
    _zone_run(recon_base, "zone_20261126_210117")
    result = rr.latest_result()
    (recon_base / "zone_20261126_210117" / "zone_context.ply").unlink()
    assert rr.verify_result(result) is False
    assert "missing" in rr.delivery_error(result)


def test_zone_primary_is_context_and_detail_is_extra(recon_base):
    _zone_run(recon_base, "zone_20261126_210117",
              detail_bytes=b"zone-detail")
    result = rr.latest_result()
    assert result["type"] == "zone"
    assert result["primary_mesh"]["path"].endswith("zone_context.ply")
    assert result["extras"][0]["path"].endswith("zone_detail.ply")


def test_object_run_writes_manifest_with_sha(recon_base):
    ply = _object_run(recon_base, "20261126_190000_tf",
                      mesh_bytes=b"abc")
    result = rr.latest_result()
    assert result["type"] == "object"
    assert result["primary_mesh"]["path"] == str(ply)
    import hashlib
    assert result["primary_mesh"]["sha256"] == \
        hashlib.sha256(b"abc").hexdigest()


def test_manifest_is_atomic_and_corruption_tolerated(recon_base):
    _object_run(recon_base, "20261126_190000_tf")
    manifest = recon_base / "20261126_190000_tf" / rr.RESULT_FILENAME
    manifest.write_text("{corrupt")
    # corrupt manifest -> run ignored, not a crash
    assert rr.latest_result() is None
    assert os.path.exists(manifest)


# ---- G1V2: organized V2 artifacts (geometry/color/texture/metadata) ----

def _run_with_artifacts(base, run_id):
    run_dir = base / run_id
    run_dir.mkdir()
    ply = run_dir / "zone_context.ply"
    ply.write_bytes(b"zone-context")
    color = run_dir / "color"
    color.mkdir()
    (color / "mesh_vertex_color.ply").write_bytes(b"colored")
    rr.write_result(run_dir, "zone", primary_path=ply, source="ui_session",
                    artifacts={"vertex_color":
                               "color/mesh_vertex_color.ply"})
    return run_dir


def test_artifacts_recorded_with_sha(recon_base):
    run_dir = _run_with_artifacts(recon_base, "zone_20261127_170000")
    result = rr.latest_result()
    assert len(result["artifacts"]) == 1
    artifact = result["artifacts"][0]
    assert artifact["role"] == "vertex_color"
    import hashlib
    assert artifact["sha256"] == hashlib.sha256(
        (run_dir / "color" / "mesh_vertex_color.ply").read_bytes()).hexdigest()


def test_find_artifact_returns_verified_path(recon_base):
    run_dir = _run_with_artifacts(recon_base, "zone_20261127_170000")
    result = rr.latest_result()
    path = rr.find_artifact(result, "vertex_color")
    assert path == run_dir / "color" / "mesh_vertex_color.ply"


def test_find_artifact_rejects_unknown_role(recon_base):
    _run_with_artifacts(recon_base, "zone_20261127_170000")
    result = rr.latest_result()
    assert rr.find_artifact(result, "texture_obj") is None


def test_find_artifact_rejects_sha_mismatch(recon_base):
    run_dir = _run_with_artifacts(recon_base, "zone_20261127_170000")
    (run_dir / "color" / "mesh_vertex_color.ply").write_bytes(b"tampered")
    result = rr.latest_result()
    assert rr.find_artifact(result, "vertex_color") is None


def test_find_artifact_rejects_deleted_file(recon_base):
    run_dir = _run_with_artifacts(recon_base, "zone_20261127_170000")
    (run_dir / "color" / "mesh_vertex_color.ply").unlink()
    result = rr.latest_result()
    assert rr.find_artifact(result, "vertex_color") is None


def test_package_zip_contains_primary_and_artifacts(recon_base):
    import zipfile
    _run_with_artifacts(recon_base, "zone_20261127_170000")
    result = rr.latest_result()
    zip_path = recon_base.parent / "package.zip"
    count = rr.package_zip(result, zip_path)
    assert count == 4  # primary + artifact + manifest + generated README
    with zipfile.ZipFile(zip_path) as bundle:
        names = bundle.namelist()
    assert any(n.endswith("zone_context.ply") for n in names)
    # A4: sub-directory structure preserved in the archive
    assert any("color/mesh_vertex_color.ply" in n for n in names)
    assert any(n.endswith(rr.RESULT_FILENAME) for n in names)
    assert any(n.endswith("README.txt") for n in names)


def test_zip_available_without_zip_role(recon_base):
    # A2 contract: the ZIP is generated on the fly by /mesh/package.zip;
    # it is NOT an artifact role and must stay available (the console
    # select must never disable it for lacking a role entry).
    import zipfile
    _run_with_artifacts(recon_base, "zone_20261127_170001")
    result = rr.latest_result()
    assert "zip" not in {a["role"] for a in result["artifacts"]}
    zip_path = recon_base.parent / "package.zip"
    assert rr.package_zip(result, zip_path) >= 4
    with zipfile.ZipFile(zip_path) as bundle:
        assert bundle.testzip() is None


def test_console_select_never_disables_geometry_or_zip():
    # A2 UI contract test: refreshMesh keeps 'geometry' and 'zip' enabled
    # whenever a mesh is available — only artifact-backed options follow
    # the roles list.
    from g1_recon import console_page
    source = console_page.PAGE
    assert "refreshMesh" in source
    assert "ALWAYS" in source and "'geometry', 'zip'" in source


def test_zip_reports_missing_files_honestly(recon_base):
    import zipfile
    # zone-like run: no texture OBJ/MTL/PNG (skip recorded), no scan report
    run_dir = recon_base / "zone_20261127_170002"
    run_dir.mkdir()
    ply = run_dir / "zone_context.ply"
    ply.write_bytes(b"zone-context")
    (run_dir / "color").mkdir()
    (run_dir / "color" / "mesh_vertex_color.ply").write_bytes(b"colored")
    (run_dir / "texture").mkdir()
    (run_dir / "texture" / "texture_metrics.json").write_text(
        '{"skipped": true, "reason": "trop dense"}')
    (run_dir / "metadata").mkdir()
    (run_dir / "metadata" / "camera_intrinsics.json").write_text("{}")
    rr.write_result(run_dir, "zone", primary_path=ply, source="ui_session",
                    artifacts={
                        "vertex_color": "color/mesh_vertex_color.ply",
                        "texture_metrics": "texture/texture_metrics.json",
                        "camera_intrinsics": "metadata/camera_intrinsics.json",
                        "poses": "metadata/poses.json",  # MISSING on purpose
                    })
    result = rr.latest_result()
    zip_path = recon_base.parent / "package.zip"
    rr.package_zip(result, zip_path)
    with zipfile.ZipFile(zip_path) as bundle:
        names = bundle.namelist()
        readme = bundle.read(
            f"zone_20261127_170002/README.txt").decode()
    assert not any("mesh_textured.obj" in n for n in names)
    assert "Fichiers indisponibles" in readme
    assert "texture/mesh_textured.obj" in readme
    assert "metadata/poses.json" in readme  # missing artifact reported
    assert "trop dense" in readme           # honest skip reason quoted


def test_zip_includes_late_metadata_and_excludes_mismatch(recon_base):
    import zipfile
    run_dir = _run_with_artifacts(recon_base, "zone_20261127_170003")
    # file copied after the manifest (e.g. scan report): included as-is
    (run_dir / "metadata").mkdir()
    (run_dir / "metadata" / "scan_report.yaml").write_text(
        "duration_s: 82.1\n")
    # recorded artifact whose file was modified afterwards: EXCLUDED
    (run_dir / "color" / "mesh_vertex_color.ply").write_bytes(b"tampered")
    result = rr.latest_result()
    zip_path = recon_base.parent / "package.zip"
    rr.package_zip(result, zip_path)
    with zipfile.ZipFile(zip_path) as bundle:
        names = bundle.namelist()
        readme = bundle.read(
            "zone_20261127_170003/README.txt").decode()
    assert any("scan_report.yaml" in n for n in names)
    assert not any("mesh_vertex_color.ply" in n for n in names)
    assert "sha256 incohérent" in readme


def test_package_zip_never_serves_failed_run(recon_base):
    import zipfile
    failed = recon_base / "failed_zone_20261127_180000"
    failed.mkdir()
    rr.write_result(failed, "zone", success=False, source="ui_session",
                    error="boom")
    result = rr.latest_result()
    assert result["success"] is False
    zip_path = recon_base.parent / "package.zip"
    count = rr.package_zip(result, zip_path)
    # only the manifest + the generated README; no mesh of a failed run
    with zipfile.ZipFile(zip_path) as bundle:
        names = bundle.namelist()
    assert count == 2
    assert all(n.endswith(rr.RESULT_FILENAME) or
               n.endswith("README.txt") for n in names)
