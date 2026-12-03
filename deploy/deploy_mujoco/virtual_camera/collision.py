"""Collision robot entier vs scène (contrainte d) via mj_geomDistance.

Préfiltre par sphère englobante (geom_aabb + geom_size) pour éviter le produit
cartésien complet (la scène métro a des milliers de geoms) puis distance exacte
par paire candidate. Sont exclus de la vérification : les geoms du robot
(sous-arbre pelvis) et les geoms purement visuels de la scène (contype=0 ET
conaffinity=0 — classes 'visuel' de la scène métro) : ce sont les mêmes règles
que le contact MuJoCo. Les geoms de collision (groupe 3, hulls) comptent.

Rejet si distance < marge (défaut 0.02 m) ou si contact effectif (d.ncon).

EXCLUSIONS (nominales pour un robot debout) : les geoms PLAN (le sol) — le
robot posé dessus génère contacts et distance nulle en permanence. Une
pénétration du sol n'est donc pas détectée par ce check : c'est couvert par la
procédure de placement (descente au contact, virtual_robot.settle_to_ground).
Limitation documentée dans le rapport.
"""

import numpy as np

import mujoco

DEFAULT_MARGIN_M = 0.02


def _robot_geom_ids(m) -> np.ndarray:
    pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    if pelvis < 0:
        return np.empty(0, dtype=int)
    bodies = set()
    for b in range(m.nbody):
        cur = b
        while cur > 0:
            if cur == pelvis:
                bodies.add(b)
                break
            cur = int(m.body_parentid[cur])
    return np.array(
        [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies], dtype=int
    )


def _scene_collision_geom_ids(m, robot_ids: np.ndarray) -> np.ndarray:
    robot = set(int(g) for g in robot_ids)
    out = []
    for g in range(m.ngeom):
        if g in robot:
            continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue  # sol : contact nominal du robot debout (voir docstring)
        if int(m.geom_contype[g]) == 0 and int(m.geom_conaffinity[g]) == 0:
            continue  # visuel pur (classe 'visuel' de la scène métro)
        out.append(g)
    return np.array(out, dtype=int)


def _bounding_sphere(m, g: int) -> tuple[np.ndarray, float]:
    """Centre de la sphère englobante dans le repère du BODY du geom + rayon."""
    center = np.asarray(m.geom_pos[g], dtype=np.float64)
    r = float(np.max(m.geom_size[g])) if m.geom_size[g].size else 0.1
    # mesh geoms : aabb local (offset + demi-tailles), relatif au frame du geom
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        aabb = m.geom_aabb[g][:3]
        r = float(np.linalg.norm(m.geom_aabb[g][3:6]) / 2.0)
        center = center + aabb
    return center, r


class SceneCollisionChecker:
    def __init__(self, m, margin_m: float = DEFAULT_MARGIN_M):
        self.m = m
        self.margin = float(margin_m)
        self.robot_ids = _robot_geom_ids(m)
        self.scene_ids = _scene_collision_geom_ids(m, self.robot_ids)
        self._spheres = {
            int(g): _bounding_sphere(m, g) for g in self.scene_ids
        }

    def _world_sphere(self, d, g: int) -> tuple[np.ndarray, float]:
        m = self.m
        body = int(m.geom_bodyid[g])
        local, r = self._spheres[int(g)]
        world = d.xpos[body] + d.xmat[body].reshape(3, 3) @ local
        return world, r

    def check(self, d) -> tuple[bool, str]:
        """
        True si le robot (pose courante de d) est SANS collision et à plus de
        `margin` de tout geom de collision de la scène. Raison explicite sinon.
        """
        m = self.m
        plane_ids = {
            int(g) for g in range(m.ngeom)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE
        }
        if d.ncon > 0:
            for i in range(d.ncon):
                c = d.contact[i]
                if int(c.geom1) in plane_ids or int(c.geom2) in plane_ids:
                    continue  # contact sol = nominal
                if (int(c.geom1) in set(int(g) for g in self.robot_ids)
                        or int(c.geom2) in set(int(g) for g in self.robot_ids)):
                    names = (
                        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1),
                        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2),
                    )
                    return False, f"contact effectif robot-scène ({names[0]} x {names[1]})"

        # Sphères robot (monde)
        rob_spheres = []
        for g in self.robot_ids:
            center, r = _bounding_sphere(m, int(g))
            world = d.xpos[int(m.geom_bodyid[g])] + (
                d.xmat[int(m.geom_bodyid[g])].reshape(3, 3) @ center
            )
            rob_spheres.append((world, r))

        reach = self.margin + 0.10
        candidates = []
        for g in self.scene_ids:
            sc, sr = self._world_sphere(d, int(g))
            for wc, wr in rob_spheres:
                if np.linalg.norm(sc - wc) <= sr + wr + reach:
                    candidates.append(int(g))
                    break

        fromto = np.zeros(6)
        for g in self.scene_ids:
            if g not in candidates:
                continue
            for rg in self.robot_ids:
                dist = mujoco.mj_geomDistance(
                    m, d, int(rg), int(g), reach, fromto
                )
                if dist < 0:  # distmax dépassé : pas d'info, paire ignorée
                    continue
                if dist < self.margin:
                    names = (
                        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(rg)),
                        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)),
                    )
                    return False, (
                        f"robot trop près d'un obstacle ({names[0]} x {names[1]}, "
                        f"dist={dist:.3f} m < marge {self.margin:.3f} m)"
                    )
        return True, ""
