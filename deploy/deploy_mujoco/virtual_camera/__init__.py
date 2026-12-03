"""virtual_camera — caméra virtuelle fidèle au robot pour le G1 en simulation.

Principe (voir docs/CAMERA_VIRTUELLE_RAPPORT.md) : la caméra virtuelle n'est PAS
une caméra libre. On place le ROBOT (base libre + joints du contrat, mapping par
nom), la pose de caméra découle de la cinématique MuJoCo (mj_forward). Une pose
impossible pour le G1 est refusée avec une raison explicite.

Modules :
    capabilities   — capacités effectives contrôleur × plafonds serveur (contrainte b)
    virtual_robot  — placement du robot par noms de joints + FK (contrainte a)
    occupancy      — carte d'occupation construite UNIQUEMENT du LiDAR virtuel (contrainte c)
    reachability   — trajectoire fastsac (pas de recul : pivoter puis avancer) (contrainte c)
    collision      — robot entier vs scène via mj_geomDistance (contrainte d)
    perturbation   — erreur d'arrivée, graine fixée (contrainte e)
    noise          — bruit de profondeur, pixels invalides (contrainte g)
    keyframes      — écriture des keyframes sur disque (tâche D)
    session        — orchestrateur : liste de poses -> captures hors ligne (mode fichiers)
    runner         — CLI (mode hors ligne ici ; mode ROS : voir README)

Règle d'information (contrainte k) : seul le module `evaluation` lit le XML de la
scène / les meshes de l'objet (vérité terrain). Les modules de planification ne
connaissent que le LiDAR virtuel et les capacités du contrôleur.
"""
