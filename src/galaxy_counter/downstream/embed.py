"""Extract physics and instrument embeddings from a trained model.

The two conditioning encoders are the representation:

* ``model.encoder_1``: the **physics** encoder (it sees the same object through the
  other instrument, so it can only pass on what both instruments agree on);
* ``model.encoder_2``: the **instrument** encoder (it sees *other* objects through the
  same instrument, so it can only pass on observing conditions).

Each encoder maps an image ``(C, H, W)`` to tokens ``(seq_len, D)`` (``seq_len = 4``
for 48x48 inputs with the default ResNet-18, ``D = cross_attention_dim``).
Downstream code flattens them to ``seq_len * D`` features ("flat"), or averages
over tokens to ``D`` features ("mean").
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import torch


def load_model(checkpoint_path: str, map_location: str = "cpu", **overrides):
    """Load a ``ConditionalFlowMatchingModule`` checkpoint in eval mode.

    Works for checkpoints trained with this package and for the paper checkpoints
    trained with the research code (see ``galaxy_counter.models.flow_matching.load_checkpoint``).
    """
    from galaxy_counter.models.flow_matching import load_checkpoint

    return load_checkpoint(checkpoint_path, map_location=map_location, **overrides)


def _pool(tokens: torch.Tensor, pooling: str) -> torch.Tensor:
    if pooling == "flat":
        return tokens.flatten(1)
    if pooling == "mean":
        return tokens.mean(dim=1)
    raise ValueError(f"pooling must be 'flat' or 'mean', got {pooling!r}")


@torch.no_grad()
def encode(
    model,
    images: torch.Tensor | Iterable[torch.Tensor],
    pooling: str = "flat",
    batch_size: int = 256,
    device: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Physics and instrument embeddings of a stack of images.

    Args:
        model: a trained ``ConditionalFlowMatchingModule`` (or anything with
            ``encoder_1`` / ``encoder_2``).
        images: (N, C, H, W) tensor, or an iterable of (B, C, H, W) batches,
            normalized exactly like the training data.
        pooling: "flat" (seq_len * D features) or "mean" (D features).

    Returns:
        ``(physics, instrument)`` arrays of shape (N, F).
    """
    device = device or next(model.parameters()).device
    batches = images.split(batch_size) if torch.is_tensor(images) else images
    phys, inst = [], []
    for x in batches:
        x = x.to(device, dtype=torch.float32)
        phys.append(_pool(model.encoder_1(x), pooling).cpu())
        inst.append(_pool(model.encoder_2(x), pooling).cpu())
    return torch.cat(phys).numpy(), torch.cat(inst).numpy()


@torch.no_grad()
def embed_generic_dataset(
    model,
    dataset,
    pooling: str = "flat",
    batch_size: int = 256,
    max_items: Optional[int] = None,
    indices: Optional[Sequence[int]] = None,
):
    """Embeddings of both views of the anchors of a ``GenericNeighborsDataset``.

    By default every anchor, in dataset order; ``max_items`` keeps the first N and
    ``indices`` selects specific anchor positions. Returns a dict with keys
    ``physics_<name>`` and ``instrument_<name>`` for both survey names (arrays of
    shape (N, F)), plus ``rows`` (file rows, for labels).
    """
    from galaxy_counter.data.generic import GenericPairsDataset

    pairs = GenericPairsDataset(dataset)
    if indices is None:
        n = len(pairs) if max_items is None else min(max_items, len(pairs))
        indices = np.arange(n)
    indices = np.asarray(indices, dtype=np.int64)
    name_a, name_b = dataset.survey_names
    views_a = torch.stack([pairs[int(i)][0] for i in indices])
    views_b = torch.stack([pairs[int(i)][1] for i in indices])
    pa, ia = encode(model, views_a, pooling, batch_size)
    pb, ib = encode(model, views_b, pooling, batch_size)
    return {
        f"physics_{name_a}": pa, f"instrument_{name_a}": ia,
        f"physics_{name_b}": pb, f"instrument_{name_b}": ib,
        "rows": dataset.anchor_rows[indices],
    }
