"""Bruit de profondeur paramétrable, graine fixée, désactivable (contrainte g).

Modèle : erreur gaussienne d'écart-type sigma(z) = k * z^2 (ordre de grandeur
fiche Intel D435i : "<2% d'erreur de range à 4 m en conditions optimales" ->
sigma(4 m) ~ 0.08 m -> k ~ 0.005 1/m ; valeur DÉFAUT 0.005, source : fiche
technique Intel D400 Series (doc 337029), à confirmer sur le PDF officiel et
par mesure sur le robot réel). Le bruit s'applique à la profondeur uint16 (mm)
APRÈS rendu, pixel par pixel, sur les pixels valides.

Pixels invalides (= 0) :
  - hors fenêtre [min_depth (0.30 m), max_depth (portée du far plane de la
    scène)] ;
  - dropout aléatoire (taux paramétrable, défaut 0) ;
  - surfaces sombres / spéculaires : si le RGB est fourni et le paramètre actif
    (défaut OFF en sim, matériaux connus), luminance < seuil -> invalide.
"""

import numpy as np

DEFAULTS = {
    "k_noise_per_m": 0.005,     # 1/m : sigma(z) = k * z^2 (voir docstring)
    "min_depth_m": 0.30,        # fenêtre D435i nominale (fiche Intel)
    "max_depth_m": 10.0,        # au-delà -> invalide (ajusté au far plane par l'appelant)
    "dropout_rate": 0.0,        # fraction de pixels valides mis à 0 (trous)
    "dark_luma_threshold": 0,   # 0 = inactif ; sinon luminance RGB [0..255] < seuil -> 0
}


class DepthNoiseModel:
    def __init__(self, seed: int = 0, **overrides):
        self.params = dict(DEFAULTS)
        self.params.update({k: v for k, v in overrides.items() if v is not None})
        self.rng = np.random.default_rng(int(seed))

    def apply(self, depth_mm: np.ndarray, rgb: np.ndarray | None = None) -> np.ndarray:
        """
        depth_mm : (H, W) uint16 (0 = invalide déjà géré). Retour : copie bruitée.
        Déterministe pour (depth_mm, rgb) à graine fixée.
        """
        p = self.params
        out = depth_mm.astype(np.uint16).copy()
        valid = out > 0
        if not np.any(valid):
            return out

        z_m = out[valid].astype(np.float64) / 1000.0

        # 1) fenêtre de validité
        in_window = (z_m >= p["min_depth_m"]) & (z_m <= p["max_depth_m"])

        # 2) bruit gaussien sigma = k z^2 (sur les pixels valides in-window)
        sigma = p["k_noise_per_m"] * z_m ** 2
        noisy = z_m + self.rng.normal(0.0, 1.0, z_m.shape) * sigma

        # 3) dropout
        keep = self.rng.random(z_m.shape) >= p["dropout_rate"]

        ok = in_window & keep
        vals = np.where(ok, np.clip(noisy * 1000.0, 0, 65535), 0.0)

        result = np.zeros_like(out)
        result[valid] = vals.astype(np.uint16)

        # 4) surfaces sombres (optionnel, RGB fourni)
        if rgb is not None and p["dark_luma_threshold"] > 0:
            luma = (
                0.299 * rgb[..., 0].astype(np.float32)
                + 0.587 * rgb[..., 1].astype(np.float32)
                + 0.114 * rgb[..., 2].astype(np.float32)
            )
            dark = luma < p["dark_luma_threshold"]
            result[dark & (result > 0)] = 0

        return result
