#!/usr/bin/env bash
# Lance tous les essais SANS robot et enregistre commandes + sorties dans un fichier, à recopier dans
# DEMANDE-DE-REVIEW.md (« Ce qui a été testé »). Rien ici ne parle au robot : simulation en mémoire, ou DDS sur
# l'interface lo et le domaine 1.
#
#   cd deploy && bash g1d_mains/outils/preuves.sh            # sortie : g1d_mains/PREUVES-<date>.txt
#
# Prérequis : Linux, requirements.txt installé (mujoco, unitree_sdk2py). Les étapes qui échouent sont notées
# ÉCHEC avec leur code de sortie : ne pas les recopier comme réussies.
set -u
cd "$(dirname "$0")/../.." || exit 1
SORTIE="g1d_mains/PREUVES-$(date +%Y%m%d-%H%M%S).txt"
PY="${PYTHON:-python3}"

etape() {  # etape "titre" commande...   (code de sortie attendu : 0, ou $ATTENDU)
  local titre="$1"; shift
  local attendu="${ATTENDU:-0}"
  { echo; echo "=== $titre"; echo "\$ $*"; } | tee -a "$SORTIE"
  "$@" 2>&1 | tee -a "$SORTIE"
  local code=${PIPESTATUS[0]}
  echo "--> code de sortie $code (attendu $attendu) $([ "$code" -eq "$attendu" ] && echo OK || echo ÉCHEC)" \
    | tee -a "$SORTIE"
}

{
  echo "Preuves g1d_mains — $(date -Iseconds)"
  echo "Commit : $(git rev-parse HEAD 2>/dev/null) $(git status --porcelain | grep -q . && echo '(ARBRE MODIFIÉ, non committé)')"
  echo "Système : $(uname -srm) ; $(lsb_release -ds 2>/dev/null)"
  echo "Python : $($PY --version 2>&1)"
} | tee "$SORTIE"

etape "Versions installées" "$PY" -m pip freeze
etape "Tests (dont MuJoCo)" "$PY" -B -m pytest -v -p no:cacheprovider g1d_mains/tests
etape "Mutations : chaque ligne de sécurité cassée doit faire rougir un test" "$PY" -B -m g1d_mains.outils.verifier_mutations
etape "Posture : inclinaison de l'avant-bras (URDF)" "$PY" -B -m g1d_mains.outils.inclinaison_avant_bras
etape "Simulation MuJoCo, autotest (mains synthétiques, perte de main gauche 12-13,5 s)" \
  "$PY" -B -m g1d_mains --mode sim --source synthetique --headless --duree 30 --verifier
etape "Simulation MuJoCo, Ctrl-C (SIGINT) au bout de 20 s : retour à la pose de départ puis arrêt" \
  timeout --preserve-status -s INT 20 "$PY" -B -m g1d_mains --mode sim --source synthetique --headless

# Caméras (lecture seule) : il faut un écran pour la fenêtre.
if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
  "$PY" -B -m g1d_mains.serveur_cameras --duree 9 >>"$SORTIE.cameras.log" 2>&1 &
  MIRE=$!
  sleep 2
  etape "Caméras : fenêtre contre la mire de test (127.0.0.1), 5 s" \
    "$PY" -B -m g1d_mains.cameras --hote 127.0.0.1 --duree 5
  wait "$MIRE" 2>/dev/null
  etape "Caméras : vues MuJoCo tête + poignets pendant l'autotest (--cameras)" \
    "$PY" -B -m g1d_mains --mode sim --source synthetique --headless --duree 20 --verifier --cameras
else
  echo; echo "=== Caméras : pas d'écran (DISPLAY vide), essais de fenêtre sautés" | tee -a "$SORTIE"
fi

# Chaîne DDS réelle (SDK Unitree, CRC) contre le simulateur DDS, interface lo, domaine 1.
lancer_simulateur() {
  "$PY" -B -m g1d_mains.simulateur_dds --headless >>"$SORTIE.simulateur.log" 2>&1 &
  SIM=$!
  sleep 5
}
lancer_simulateur
etape "DDS (domaine 1, lo) : dry-run, doit afficher DRY-RUN et ne rien publier" \
  timeout --preserve-status -s INT 15 "$PY" -B -m g1d_mains --mode sim-dds --source synthetique
etape "DDS (domaine 1, lo) : envoi, téléop synthétique 25 s" \
  "$PY" -B -m g1d_mains --mode sim-dds --source synthetique --envoyer --duree 25 </dev/null
kill "$SIM" 2>/dev/null; wait "$SIM" 2>/dev/null
lancer_simulateur
( sleep 20; kill "$SIM" ) &
etape "DDS : simulateur coupé au bout de 20 s -> « rt/lowstate muet : on tient la dernière consigne »" \
  "$PY" -B -m g1d_mains --mode sim-dds --source synthetique --envoyer --duree 30 </dev/null
wait 2>/dev/null
ATTENDU=2 etape "DDS : rien en face (simulateur arrêté) -> arrêt sans rien publier (code 2 attendu)" \
  "$PY" -B -m g1d_mains --mode sim-dds --source synthetique --envoyer --duree 5 </dev/null

echo; echo "Fichier écrit : $SORTIE (journal du simulateur : $SORTIE.simulateur.log)"
