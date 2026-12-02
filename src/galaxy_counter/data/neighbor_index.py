"""Build same-instrument neighbour indices from sky positions.

The model needs, for every object, a few *other* objects observed by the same
instrument under similar conditions. On a survey, objects that are close on
the sky share PSF, depth, sky background and calibration, so a sky k-nearest-
neighbour search is a good proxy (the HSC x Legacy file used a 0.05 deg radius
and kept up to 100 neighbours per object).

If your data has no sky positions, any key that groups objects by observing
conditions works: exposure id, night, detector, tile. Build the index from that
grouping instead (see :func:`group_neighbors`).
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def sky_neighbors(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    k: int,
    radius_deg: float,
    candidate_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Up to ``k`` nearest candidates within ``radius_deg`` of each object.

    Args:
        ra_deg, dec_deg: positions of all N rows, in degrees.
        k: number of neighbour slots per row.
        radius_deg: search radius in degrees.
        candidate_mask: (N,) bool, rows allowed as neighbours (e.g. rows that
            have an image from this instrument). Defaults to all rows.

    Returns:
        ``(idx, dist_deg)``, both (N, k); ``idx`` is -1 and ``dist_deg`` is NaN
        in unused slots. A row is never its own neighbour.
    """
    from sklearn.neighbors import BallTree

    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    n = len(ra)
    cand = np.ones(n, bool) if candidate_mask is None else np.asarray(candidate_mask, bool)
    cand_rows = np.flatnonzero(cand)

    idx = np.full((n, k), -1, dtype=np.int64)
    dist = np.full((n, k), np.nan, dtype=np.float32)
    if len(cand_rows) == 0:
        return idx, dist

    tree = BallTree(np.c_[dec[cand_rows], ra[cand_rows]], metric="haversine")
    ind, d = tree.query_radius(np.c_[dec, ra], r=np.radians(radius_deg), return_distance=True, sort_results=True)
    for i in range(n):
        rows = cand_rows[ind[i]]
        keep = rows != i
        rows, di = rows[keep][:k], d[i][keep][:k]
        idx[i, : len(rows)] = rows
        dist[i, : len(rows)] = np.degrees(di)
    return idx, dist


def group_neighbors(
    group_id: np.ndarray,
    k: int,
    candidate_mask: Optional[np.ndarray] = None,
    seed: int = 0,
) -> np.ndarray:
    """Up to ``k`` random other members of the same group (exposure, night, tile, ...).

    Returns (N, k) int64 indices, -1 in unused slots.
    """
    rng = np.random.default_rng(seed)
    group_id = np.asarray(group_id)
    n = len(group_id)
    cand = np.ones(n, bool) if candidate_mask is None else np.asarray(candidate_mask, bool)
    idx = np.full((n, k), -1, dtype=np.int64)
    members = {}
    for g in np.unique(group_id):
        members[g] = np.flatnonzero((group_id == g) & cand)
    for i in range(n):
        pool = members[group_id[i]]
        pool = pool[pool != i]
        if len(pool):
            pick = rng.choice(pool, size=min(k, len(pool)), replace=False)
            idx[i, : len(pick)] = pick
    return idx
