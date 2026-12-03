"""Casse une ligne de sécurité à la fois et vérifie qu'au moins un test rougit (sinon le test ne prouve rien).

    cd deploy && python -B -m g1d_mains.outils.verifier_mutations

Chaque fichier est restauré après son essai. Code de sortie 1 si une mutation survit.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

PAQUET = Path(__file__).resolve().parents[1]
DEPLOY = PAQUET.parent
LENT = "g1d_mains/tests/test_lanceur.py"  # essais de bout en bout (~1 min) : hors mutations

# (fichier relatif au paquet, texte exact, texte cassé, ce que la mutation simule)
MUTATIONS = [
    (
        "mapping.py",
        "return q_ouverte * (1.0 - min(max(fermeture, 0.0), 1.0))",
        "return q_ouverte * min(max(fermeture, 0.0), 1.0)",
        "convention pince inversée (0 = ouverte)",
    ),
    (
        "mapping.py",
        "    pas = vitesse_max * dt\n",
        "    pas = 10 * vitesse_max * dt\n",
        "limiteur de vitesse x10",
    ),
    (
        "mapping.py",
        "rel = angles_xyz(r_neutre.T @ r_main)",
        "rel = angles_xyz(r_main)",
        "poignet en absolu (sans neutre)",
    ),
    (
        "pont.py",
        "m.mode, m.kp, m.kd = 0, 0.0, 0.0",
        "m.mode, m.kp, m.kd = 1, 300.0, 3.0",
        "emplacements absents activés",
    ),
    (
        "pont.py",
        "m.q, m.dq, m.tau = float(etat.q[i]), 0.0, 0.0",
        "m.q, m.dq, m.tau = 0.0, 0.0, 0.0",
        "départ à 0 rad au lieu de la mesure",
    ),
    (
        "pont.py",
        "        if self.envoyer:\n            self.transport.publier",
        "        if True:\n            self.transport.publier",
        "dry-run qui publie",
    ),
    (
        "pont.py",
        "                cible = self._publie[i] if perime else self._cibles[i]",
        "                cible = self._cibles[i]",
        "rt/lowstate muet ignoré",
    ),
    (
        "pont.py",
        "            q = min(max(q, mesure - ecart), mesure + ecart)",
        "            pass",
        "consigne non gardée près de la mesure",
    ),
    (
        "pont.py",
        "        if i not in TELEOP:\n",
        "        if False:\n",
        "téléop autorisée sur tous les moteurs",
    ),
    (
        "teleop.py",
        "                    m.ref = np.array([publie[i] for i in POIGNETS[cote]])",
        "                    m.ref = np.zeros(3)",
        "référence poignet absolue 0",
    ),
    (
        "teleop.py",
        "                m.r_neutre = e.r_main.copy()\n",
        "                m.r_neutre = m.r_neutre if m.r_neutre is not None else e.r_main.copy()\n",
        "neutre non recapté au retour",
    ),
    (
        "slots.py",
        'PINCES: dict[str, int] = {"left": 31, "right": 33}',
        'PINCES: dict[str, int] = {"left": 32, "right": 34}',
        "mauvais emplacements de pince",
    ),
    (
        "../deploy_mujoco/leap_ros_publisher.py",
        "        if frame is None or frame[0] == self._last_published_id:",
        "        if frame is None:",
        "publieur qui répète la dernière trame",
    ),
]


def main() -> int:
    """Rend 0 si chaque mutation fait rougir au moins un test."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")  # pas de .pyc périmé entre deux essais
    survivantes = 0
    for fichier, avant, apres, quoi in MUTATIONS:
        chemin = (PAQUET / fichier).resolve()
        texte = chemin.read_text(encoding="utf-8")
        if texte.count(avant) != 1:
            print(f"INTROUVABLE | {quoi} | {fichier}")
            survivantes += 1
            continue
        chemin.write_text(texte.replace(avant, apres), encoding="utf-8")
        try:
            commande = [sys.executable, "-B", "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"]
            commande += ["g1d_mains/tests", f"--ignore={LENT}"]
            r = subprocess.run(commande, cwd=DEPLOY, capture_output=True, text=True, env=env, check=False)
        finally:
            chemin.write_text(texte, encoding="utf-8")
        echoue = [ligne[7:] for ligne in r.stdout.splitlines() if ligne.startswith("FAILED")]
        if r.returncode == 0:
            survivantes += 1
        verdict = "ROUGE" if r.returncode else "VERT, test à renforcer"
        print(f"{verdict} | {quoi} | {echoue[0] if echoue else ''}")
    print(f"{len(MUTATIONS) - survivantes}/{len(MUTATIONS)} mutations détectées")
    return 1 if survivantes else 0


if __name__ == "__main__":
    sys.exit(main())
