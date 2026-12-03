"""Street-light illumination baked into surface vertices.

Real-time lights are expensive, so every lamp's light on the ground is computed once at
import time and stored per vertex (as the alpha channel of the vertex colour). At night the
game shows it as emitted light; a few real lights near the camera add the dynamic part.

Since tile format 0.4 only road surfaces are baked here; the game computes the glow on the
terrain itself from lamps.bin with a copy of this model (contract tile-0.4). Changing the model
or its constants therefore needs the same change in the game (and a format bump), or road and
terrain light stop matching.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

LAMP_REACH = 30.0  # m, horizontal radius of influence of one lamp
MAX_LEVEL = 1.5  # illumination that maps to the full value (overlapping lamps saturate)


def bake(vertices: np.ndarray, heads: np.ndarray) -> np.ndarray:
    """Normalised illumination 0..1 at `vertices` (n, 3: x, y, z) from lamp heads (m, 3).

    Point-light model with the cosine law: E = h / r^3, normalised so that the spot right
    under a lamp gets 1 (E * h^2). Lamps below a vertex contribute nothing.
    """
    out = np.zeros(len(vertices), np.float32)
    if len(heads) == 0 or len(vertices) == 0:
        return out
    tree = cKDTree(heads[:, [0, 2]])
    for k, lamps in enumerate(tree.query_ball_point(vertices[:, [0, 2]], LAMP_REACH)):
        if not lamps:
            continue
        d = heads[lamps] - vertices[k]
        h = d[:, 1]
        ok = h > 0.5
        if not ok.any():
            continue
        r = np.linalg.norm(d[ok], axis=1)
        out[k] = np.sum((h[ok] / r) ** 3)
    return np.clip(out / MAX_LEVEL, 0.0, 1.0)
