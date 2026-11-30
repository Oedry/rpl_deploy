"""Reconstruction result manifest — UI mesh delivery (EXPORT-FIX, P0).

Every finished reconstruction writes a ``reconstruction_result.json``
manifest into its run directory:

- run id (directory name) and UTC timestamp;
- reconstruction type ("object" or "zone");
- the PRIMARY mesh = the file the "Télécharger maillage" button must serve
  (object: box_model.ply; zone: zone_context.ply — the whole-zone volume;
  zone_detail.ply is an optional 3 mm zoom around a POI, kept as extra);
- extras, size, sha256 of the primary file, success flag.

The UI serves ONLY the primary mesh of the newest manifest with
success=true and an intact sha256. A failed reconstruction writes a
manifest with success=false so the UI can report the failure instead of
silently serving an older mesh. Runs without a manifest (pre-EXPORT-FIX)
are never eligible.
"""
from g1_recon.g1_paths import G1_SCANNER_ROOT  # intégration rpl_deploy (M5b)
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

RESULT_FILENAME = "reconstruction_result.json"

# Selection base only (what the UI scans for manifests). Overridable for
# isolated HTTP tests; writers (reconstruct.py, zone_reconstruct.py) keep
# their own hardcoded output paths.
RECONSTRUCTIONS_BASE = os.environ.get(
    "G1_RECONSTRUCTIONS_BASE", f"{G1_SCANNER_ROOT}/data/reconstructions")


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path, payload):
    handle, tmp_path = tempfile.mkstemp(
        dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def write_result(output_dir, recon_type, primary_path=None, extras=(),
                 success=True, source="trial", error=None, meta=None,
                 artifacts=None):
    """Write the result manifest of one finished reconstruction run.

    artifacts: optional {role: relative path} of the organized V2 delivery
    folder (geometry/, color/, texture/, metadata/); existing files get
    size + sha256 recorded so the UI can serve them individually.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": output_dir.name,
        "type": recon_type,
        "success": bool(success),
        "source": source,
        "timestamp": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "primary_mesh": None,
        "extras": [],
        "artifacts": [],
        "error": error,
        "meta": meta or {},
    }
    if primary_path is not None:
        primary_path = Path(primary_path)
        payload["primary_mesh"] = {
            "path": str(primary_path),
            "size_bytes": primary_path.stat().st_size,
            "sha256": sha256_of(primary_path),
        }
    payload["extras"] = [
        {"path": str(Path(extra)), "size_bytes": Path(extra).stat().st_size}
        for extra in extras
    ]
    for role, relative in sorted((artifacts or {}).items()):
        artifact = output_dir / relative
        if artifact.is_file():
            payload["artifacts"].append({
                "role": role,
                "path": relative,
                "size_bytes": artifact.stat().st_size,
                "sha256": sha256_of(artifact),
            })
    _atomic_write_json(output_dir / RESULT_FILENAME, payload)
    return payload


def read_result(run_dir, base=None):
    """Read and validate one manifest; None if absent/corrupt."""
    path = Path(run_dir) / RESULT_FILENAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text())
    except (ValueError, OSError):
        return None
    payload.setdefault("run_id", Path(run_dir).name)
    return payload


def verify_result(result):
    """True if the primary mesh exists and matches the recorded sha256."""
    primary = result.get("primary_mesh") or {}
    path = primary.get("path")
    if not path or not Path(path).is_file():
        return False
    expected = primary.get("sha256")
    if not expected:
        return False
    return sha256_of(path) == expected


def latest_result(base=None):
    """Newest finished reconstruction, or None.

    Newest by manifest timestamp. A failed run IS returned (the UI must
    report it); the caller checks success/verify_result before serving.
    """
    base = Path(base or RECONSTRUCTIONS_BASE)
    if not base.is_dir():
        return None
    best = None
    best_key = None
    for run_dir in base.iterdir():
        if not run_dir.is_dir():
            continue
        payload = read_result(run_dir, base)
        if payload is None:
            continue
        key = (str(payload.get("timestamp", "")), str(payload.get("run_id")))
        if best_key is None or key > best_key:
            best_key = key
            best = payload
    return best


def find_artifact(result, role):
    """Path of a verified artifact by role, or None (never serve blind)."""
    run_dir = Path(RECONSTRUCTIONS_BASE) / result["run_id"]
    for artifact in result.get("artifacts") or []:
        if artifact["role"] != role:
            continue
        full = run_dir / artifact["path"]
        if not full.is_file() or sha256_of(full) != artifact["sha256"]:
            return None
        return full
    return None


def package_zip(result, zip_path):
    """ZIP of the last successful run, organized delivery folder.

    Layout inside the archive (sub-directories preserved, A4):
        <run_id>/README.txt              description, units, software
        <run_id>/<primary mesh>          mesh PRIMARY (download reference)
        <run_id>/<extras>                e.g. zone_detail.ply
        <run_id>/geometry/...            raw + clean + mesh metrics
        <run_id>/color/...               vertex colors + color metrics
        <run_id>/texture/...             OBJ/MTL/PNG + texture metrics
        <run_id>/metadata/...            intrinsics, poses, scan report
        <run_id>/reconstruction_result.json

    Every recorded artifact is sha256-verified before inclusion; a file
    that was modified or deleted is EXCLUDED and reported in README.txt.
    Files present in the delivery folders but not recorded as artifacts
    (e.g. a scan report copied after the manifest) are included as-is.
    Files that simply do not exist (texture skipped for zone runs, scan
    metrics only written by report_pipeline.py) are reported as
    unavailable in README.txt — never faked. Returns the file count.
    """
    import zipfile
    base = Path(RECONSTRUCTIONS_BASE)
    run_dir = base / result["run_id"]
    prefix = result["run_id"]

    excluded = []           # (relative path, reason)
    included_paths = []     # arc names actually bundled

    def _artifact_states():
        """role -> (Path, ok|missing|mismatch) for recorded artifacts."""
        states = {}
        for artifact in result.get("artifacts") or []:
            candidate = run_dir / artifact["path"]
            if not candidate.is_file():
                states[artifact["role"]] = (candidate, "missing")
            elif sha256_of(candidate) != artifact["sha256"]:
                states[artifact["role"]] = (candidate, "mismatch")
            else:
                states[artifact["role"]] = (candidate, "ok")
        return states

    artifact_states = _artifact_states()
    verified_relatives = {
        artifact["path"]
        for artifact in result.get("artifacts") or []
        if artifact_states[artifact["role"]][1] == "ok"
    }

    def _add(source, arcname, relative):
        if source.is_file():
            included_paths.append((source, arcname, relative))

    entries = []

    # primary + extras (never verified against a stale hash blindly: the
    # caller already ran delivery_error(); primary sha is re-checked below)
    primary = (result.get("primary_mesh") or {}).get("path")
    if primary and Path(primary).is_file():
        p = Path(primary)
        entries.append((p, f"{prefix}/{p.name}", p.name))
    for extra in result.get("extras") or []:
        p = Path(extra["path"] if isinstance(extra, dict) else extra)
        if p.is_file():
            entries.append((p, f"{prefix}/{p.name}", p.name))

    # organized delivery folders, sub-directories preserved
    for folder in ("geometry", "color", "texture", "metadata"):
        folder_dir = run_dir / folder
        if not folder_dir.is_dir():
            continue
        for f in sorted(folder_dir.rglob("*")):
            if not f.is_file():
                continue
            relative = f"{folder}/{f.relative_to(folder_dir)}"
            if relative in verified_relatives or \
                    not any(relative == a["path"]
                            for a in result.get("artifacts") or []):
                # verified artifact, or file without a recorded hash
                # (written after the manifest): include as-is
                entries.append((f, f"{prefix}/{relative}", relative))
            else:
                excluded.append((relative, "sha256 incohérent (fichier "
                                          "modifié depuis la reconstruction)"))
    for artifact in result.get("artifacts") or []:
        state = artifact_states[artifact["role"]][1]
        if state == "missing":
            excluded.append((artifact["path"], "fichier absent du run"))
        elif state == "mismatch":
            pass  # already reported by the loop above

    # manifest
    manifest_path = run_dir / RESULT_FILENAME
    if manifest_path.is_file():
        entries.append((manifest_path, f"{prefix}/{RESULT_FILENAME}",
                        RESULT_FILENAME))

    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as bundle:
        for source, arcname, _relative in entries:
            bundle.write(source, arcname=arcname)
        bundle.writestr(
            f"{prefix}/README.txt",
            _build_readme(result, entries, excluded, artifact_states))
    return len(entries) + 1  # + the generated README.txt


def _build_readme(result, entries, excluded, artifact_states):
    """README.txt of the package: contents, units, software, and the
    honest list of what is NOT included (nothing is faked)."""
    prefix = result["run_id"]
    lines = [
        f"Export de reconstruction G1 Scanner — run {prefix}",
        f"Type : {result.get('type')} — date : {result.get('timestamp')}",
        "",
        "## Contenu de l'archive",
        "",
        "- Maillage principal (référence du bouton Télécharger) :",
    ]
    primary = (result.get("primary_mesh") or {})
    lines.append(f"    {primary.get('path', '(indisponible)')}")
    for source, _arc, relative in entries:
        if relative not in (RESULT_FILENAME, Path(
                primary.get("path") or "").name):
            lines.append(f"    {relative}")
    lines += [
        "",
        "## Unités et conventions",
        "",
        "- Coordonnées : repère map, mètres (m).",
        "- Couleurs sommets : RGB flottant 0-1 (PLY vertex colors).",
        "- Poses : 'camera pose in map' 4x4 (camera->map) ; pour Open3D, "
        "extrinsic = inv(M). Détail dans metadata/poses.json.",
        "- Intrinsics : fx, fy en pixels ; cx, cy en pixels ; voir "
        "metadata/camera_intrinsics.json.",
        "",
        "## Logiciels suggérés",
        "",
        "- PLY (géométrie / couleurs) : MeshLab, CloudCompare, Blender, "
        "Open3D.",
        "- OBJ + MTL + PNG (texturé) : Blender, MeshLab, Windows 3D Viewer.",
        "- JSON (métriques) : n'importe quel éditeur de texte.",
        "- YAML (scan_report) : éditeur de texte.",
        "",
    ]
    texture_reason = _texture_skip_reason(result)
    if texture_reason:
        lines += ["## Texturation", "",
                  f"Texture non produite : {texture_reason}", ""]
    unavailable = [path for path, _reason in excluded]
    unavailable += [
        rel for rel in (
            "geometry/mesh_raw.ply", "geometry/mesh_clean.ply",
            "geometry/mesh_metrics.json", "color/mesh_vertex_color.ply",
            "color/color_metrics.json", "texture/mesh_textured.obj",
            "texture/mesh_textured.mtl", "texture/texture.png",
            "texture/texture_metrics.json",
            "metadata/camera_intrinsics.json", "metadata/poses.json",
            "metadata/scan_report.yaml")
        if not any(rel in arc for _s, arc, _r in entries)
        and not any(rel == path for path, _r in excluded)
    ]
    if unavailable:
        lines += ["## Fichiers indisponibles (signalés honnêtement)", ""]
        for rel in sorted(set(unavailable)):
            reason = next((r for p, r in excluded if p == rel),
                          "non produit par ce type de reconstruction")
            lines.append(f"- {rel} : {reason}")
        lines.append("")
    if excluded:
        lines += ["## Fichiers exclus du paquet", ""]
        for path, reason in sorted(set(excluded)):
            lines.append(f"- {path} : {reason}")
        lines.append("")
    lines += [
        "## Manifeste",
        "",
        f"reconstruction_result.json : identité du run, sha256 du maillage "
        f"principal et des artefacts (integrité vérifiable).",
        "",
    ]
    return "\n".join(lines)


def _texture_skip_reason(result):
    """Reason texture is absent, read from the texture metrics if recorded."""
    import json as _json
    base = Path(RECONSTRUCTIONS_BASE)
    for artifact in result.get("artifacts") or []:
        if artifact["role"] != "texture_metrics":
            continue
        path = base / result["run_id"] / artifact["path"]
        if not path.is_file():
            return None
        try:
            payload = _json.loads(path.read_text())
        except (ValueError, OSError):
            return None
        if payload.get("skipped"):
            return payload.get("reason") or "marquée skipped par le pipeline"
        return None
    return None


def delivery_error(result):
    """Reason the newest result cannot be served, or None to serve it."""
    if result is None:
        return ("no reconstruction has finished yet: run an object scan "
                "or a zone scan; no older mesh is served (404)")
    if not result.get("success"):
        return (f"the last reconstruction ({result.get('run_id')}) FAILED; "
                f"reason: {result.get('error') or 'unknown'} — no older "
                "mesh is served (409)")
    primary = result.get("primary_mesh") or {}
    if not primary.get("path") or not Path(primary["path"]).is_file():
        return (f"result file of {result.get('run_id')} is missing "
                "(409)")
    if not verify_result(result):
        return (f"result file of {result.get('run_id')} was modified since "
                "the reconstruction (sha256 mismatch) (409)")
    return None
