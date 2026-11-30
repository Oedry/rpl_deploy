#!/usr/bin/env python3
"""g1_paths.py — racine du scanner (intégration rpl_deploy, M5b).

Le scanner historique suppose une racine /workspace (conteneur g1_scan).
Dans le système intégré, le code est vendoré sous
<rpl_deploy>/integration/scanner et la racine est fournie par la variable
d'environnement G1_SCANNER_ROOT (définie par scripts/start_g1_scanner.sh).
Défaut : /workspace (compatibilité conteneur historique).
"""
import os

G1_SCANNER_ROOT = os.environ.get("G1_SCANNER_ROOT", "/workspace")
