"""Quick probes: how much of a property can be read off an embedding?

The paper's evaluation trains a small MLP per property on frozen embeddings and
reports R² on a held-out 10% split (``galaxy_counter.downstream.train_probes`` for the
HSC x Legacy catalogues). This module does the same with scikit-learn, so it runs
on any embeddings and any labels in seconds on a CPU.

Reading the results: a disentangled model gives high R² for physical properties
(size, shape, colour, redshift, mass) from the **physics** embedding and low R²
for observing conditions (PSF, depth, noise), and the reverse for the
**instrument** embedding. Always compare against the same probe on embeddings
from an untrained model of the same architecture: random convolutional features
already carry a lot of information.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np


def r2_probe(
    features: np.ndarray,
    target: np.ndarray,
    kind: str = "mlp",
    test_fraction: float = 0.1,
    seed: int = 0,
) -> float:
    """R² of predicting ``target`` from ``features`` on a held-out split.

    ``kind`` is "mlp" (one hidden layer of 128, early stopping; close to the
    paper's probe) or "ridge" (linear). Features and target are standardized
    using training-split statistics.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64).ravel()
    ok = np.isfinite(y) & np.isfinite(x).all(axis=1)
    x, y = x[ok], y[ok]
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=test_fraction, random_state=seed)
    mu, sd = ytr.mean(), ytr.std() + 1e-12
    if kind == "ridge":
        reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    elif kind == "mlp":
        reg = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128,), early_stopping=True,
                                                           max_iter=500, random_state=seed))
    else:
        raise ValueError(f"kind must be 'mlp' or 'ridge', got {kind!r}")
    reg.fit(xtr, (ytr - mu) / sd)
    return float(r2_score(yte, reg.predict(xte) * sd + mu))


def probe_table(
    embeddings: Mapping[str, np.ndarray],
    labels: Mapping[str, np.ndarray],
    kind: str = "mlp",
    seed: int = 0,
):
    """R² for every (embedding, label) pair, as a pandas DataFrame (labels x embeddings)."""
    import pandas as pd

    table = {
        emb_name: {lab: r2_probe(x, y, kind=kind, seed=seed) for lab, y in labels.items()}
        for emb_name, x in embeddings.items()
    }
    return pd.DataFrame(table)
