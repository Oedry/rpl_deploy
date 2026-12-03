"""Fixtures et marqueurs partagés : disponibilité GL / rclpy détectée une fois."""

import os
import shutil
import subprocess
import sys

import pytest

DEPLOY_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(DEPLOY_DIR, "..", ".."))

for _p in (DEPLOY_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _gl_available() -> bool:
    """True si un rendu offscreen MuJoCo est possible (EGL ou OSMesa)."""
    if os.environ.get("VC_FORCE_NO_GL", "0") == "1":
        return False
    code = (
        "import os;os.environ.setdefault('MUJOCO_GL','egl');"
        "import mujoco;m=mujoco.MjModel.from_xml_string('<mujoco/>');"
        "mujoco.Renderer(m,4,4)"
    )
    try:
        r = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, timeout=60,
            env={**os.environ, "MUJOCO_GL": "egl"},
        )
        if r.returncode == 0:
            return True
    except Exception:
        pass
    try:
        r = subprocess.run(
            [sys.executable, "-c", code.replace("'egl'", "'osmesa'")],
            capture_output=True, timeout=60,
            env={**os.environ, "MUJOCO_GL": "osmesa"},
        )
        return r.returncode == 0
    except Exception:
        return False


def _ros_available() -> bool:
    try:
        import rclpy  # noqa: F401
        return True
    except ImportError:
        return False


GL_AVAILABLE = _gl_available()
ROS_AVAILABLE = _ros_available()

requires_gl = pytest.mark.skipif(
    not GL_AVAILABLE, reason="rendu offscreen indisponible (pas d'EGL/OSMesa sur cette machine)"
)
requires_ros = pytest.mark.skipif(
    not ROS_AVAILABLE, reason="rclpy indisponible sur cette machine"
)


@pytest.fixture()
def terrain_43dof():
    """Modèle + data de la scène terrain 43 DDL (pas de rendu requis)."""
    import mujoco

    xml = os.path.join(DEPLOY_DIR, "scene", "rpl_terrain_43dof.xml")
    m = mujoco.MjModel.from_xml_path(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d
