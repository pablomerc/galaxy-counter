"""A dataset for *any* two instruments, read from one simple HDF5 file.

This is the dataset to start from when you bring your own data. It produces
exactly the batches the model trains on, without any HSC/Legacy-specific
preprocessing. The HSC x Legacy pipeline (``galaxy_counter.data.neighbors``)
does the same thing with survey-specific file keys and preprocessing.

HDF5 layout (one row per object)::

    images_a        (N, C, H, W) float32   view of each object from instrument A
    images_b        (N, C, H, W) float32   view from instrument B (zeros where missing)
    has_a, has_b    (N,) bool              which views exist (optional; default all True)
    neighbor_idx_a  (N, K) int64           rows observed by A under similar conditions
                                           (e.g. nearby on the sky); -1 = padding
    neighbor_idx_b  (N, K) int64           same for instrument B
    attrs["survey_names"] = ["name_a", "name_b"]   (optional; default ["a", "b"])
    <any other (N,) dataset>               catalogue columns, used as probe labels

Rules the model relies on:

* both instruments give images with the same number of channels C and the same
  size H x W (select or pad bands, and resample, before writing the file);
* images are already preprocessed (cropped, range-compressed); this class only
  normalizes with per-instrument (mean, std) and applies an optional transform;
* ``neighbor_idx_a[i]`` must point to rows whose *A* view exists, and those rows
  must not include ``i`` itself.

Rows with both views and at least one valid neighbour on each side are the
training anchors. Anchor ``i`` uses instrument A as the target when ``i`` is
even and B when it is odd (the same parity rule as the HSC x Legacy pipeline).
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

Transform = Callable[[torch.Tensor, str], torch.Tensor]


def survey_names_of(h5_path: str) -> tuple[str, str]:
    """Return the (A, B) survey names stored in the file attributes (default ("a", "b"))."""
    with h5py.File(h5_path, "r") as f:
        names = f.attrs.get("survey_names", ["a", "b"])
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in names]
    return names[0], names[1]


def compute_norm_stats(
    h5_path: str,
    num_samples: int = 2000,
    transform: Optional[Transform] = None,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Measure the per-instrument (mean, std) over a random subset of rows.

    Pass the result as ``norm`` to :class:`GenericNeighborsDataset`.
    """
    rng = np.random.default_rng(seed)
    names = survey_names_of(h5_path)
    out = {}
    with h5py.File(h5_path, "r") as f:
        for key, name in zip(("a", "b"), names):
            has = f[f"has_{key}"][:] if f"has_{key}" in f else np.ones(len(f[f"images_{key}"]), bool)
            rows = np.flatnonzero(has)
            rows = np.sort(rng.choice(rows, size=min(num_samples, len(rows)), replace=False))
            imgs = torch.from_numpy(f[f"images_{key}"][rows].astype(np.float32))
            if transform is not None:
                imgs = torch.stack([transform(im, name) for im in imgs])
            out[name] = (float(imgs.mean()), float(imgs.std()))
    return out


class GenericNeighborsDataset(Dataset):
    """Training triplets (target, same object other instrument, same-instrument neighbours).

    Args:
        h5_path: file in the layout described in the module docstring.
        max_neighbors: keep at most this many neighbours per anchor (the paper uses 5).
        norm: ``{survey_name: (mean, std)}``; images become ``(x - mean) / std``.
            ``None`` leaves images as stored. See :func:`compute_norm_stats`.
        transform: optional ``f(image, survey_name) -> image`` applied before normalization
            (e.g. a zoom to match fields of view).
        indices: optional subset of anchor positions (for train/val splits).
        random_neighbors: replace the stored neighbours with random rows of the same
            instrument. This is the "random pairs" ablation: reconstructions still
            work, but the instrument latent learns much less.
        seed: RNG seed for ``random_neighbors``.

    ``__getitem__`` returns ``(target, samegal, sameins, metadata)`` with
    ``sameins`` of shape ``(n_i, C, H, W)``; batch with
    :func:`galaxy_counter.data.neighbors.collate_neighbors`.
    """

    def __init__(
        self,
        h5_path: str,
        max_neighbors: int = 5,
        norm: Optional[dict[str, Sequence[float]]] = None,
        transform: Optional[Transform] = None,
        indices: Optional[Sequence[int]] = None,
        random_neighbors: bool = False,
        seed: int = 0,
    ):
        self.h5_path = str(h5_path)
        self.max_neighbors = int(max_neighbors)
        self.norm = norm
        self.transform = transform
        self.random_neighbors = random_neighbors
        self.seed = seed
        self.survey_names = survey_names_of(self.h5_path)
        self._file = None

        with h5py.File(self.h5_path, "r") as f:
            n = len(f["images_a"])
            has_a = f["has_a"][:].astype(bool) if "has_a" in f else np.ones(n, bool)
            has_b = f["has_b"][:].astype(bool) if "has_b" in f else np.ones(n, bool)
            nb_a = f["neighbor_idx_a"][:]
            nb_b = f["neighbor_idx_b"][:]
            self.label_keys = [
                k for k, d in f.items()
                if isinstance(d, h5py.Dataset) and d.shape == (n,)
                and k not in ("has_a", "has_b") and d.dtype.kind in "iufb"
            ]
        good = has_a & has_b & (nb_a >= 0).any(axis=1) & (nb_b >= 0).any(axis=1)
        anchors = np.flatnonzero(good)
        if indices is not None:
            anchors = anchors[np.asarray(indices)]
        self.anchor_rows = anchors
        self._nb = {"a": nb_a, "b": nb_b}
        self._pool = {"a": np.flatnonzero(has_a), "b": np.flatnonzero(has_b)}

    def __len__(self) -> int:
        return len(self.anchor_rows)

    def _open(self):
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r")
        return self._file

    def __getstate__(self):  # h5py handles cannot be pickled into DataLoader workers
        state = self.__dict__.copy()
        state["_file"] = None
        return state

    def _prep(self, img: np.ndarray, name: str) -> torch.Tensor:
        x = torch.from_numpy(np.asarray(img, dtype=np.float32))
        if self.transform is not None:
            x = self.transform(x, name)
        if self.norm is not None:
            mean, std = self.norm[name]
            x = (x - mean) / std
        return x

    def neighbor_rows(self, idx: int) -> np.ndarray:
        """Rows used as same-instrument neighbours for anchor position ``idx``."""
        row = int(self.anchor_rows[idx])
        key = "a" if idx % 2 == 0 else "b"
        if self.random_neighbors:
            rng = np.random.default_rng(self.seed * 1_000_003 + idx)
            pool = self._pool[key]
            pick = rng.choice(pool, size=min(self.max_neighbors + 1, len(pool)), replace=False)
            return pick[pick != row][: self.max_neighbors]
        ids = self._nb[key][row]
        return ids[ids >= 0][: self.max_neighbors]

    def __getitem__(self, idx: int):
        f = self._open()
        row = int(self.anchor_rows[idx])
        anchor_is_a = idx % 2 == 0
        tkey, okey = ("a", "b") if anchor_is_a else ("b", "a")
        tname = self.survey_names[0] if anchor_is_a else self.survey_names[1]
        oname = self.survey_names[1] if anchor_is_a else self.survey_names[0]

        target = self._prep(f[f"images_{tkey}"][row], tname)
        samegal = self._prep(f[f"images_{okey}"][row], oname)

        nb = self.neighbor_rows(idx)
        if len(nb):
            order = np.argsort(nb)  # h5py fancy indexing needs increasing indices
            imgs = f[f"images_{tkey}"][nb[order]]
            sameins = torch.stack([self._prep(im, tname) for im in imgs])
        else:
            sameins = torch.empty((0, *target.shape), dtype=target.dtype)

        metadata = {"anchor_survey": tname, "idx": int(idx), "row": row, "num_same_instrument": int(len(nb))}
        return target, samegal, sameins, metadata

    def labels(self, keys: Optional[Sequence[str]] = None) -> dict[str, np.ndarray]:
        """Catalogue columns for the anchors, in dataset order (for probes)."""
        keys = list(keys) if keys is not None else self.label_keys
        with h5py.File(self.h5_path, "r") as f:
            return {k: f[k][:][self.anchor_rows] for k in keys}


class GenericPairsDataset(Dataset):
    """Both views of each anchor, for encoding (``(view_a, view_b, metadata)``).

    Used to extract physics/instrument embeddings for both instruments after
    training; batch with the default collate after dropping metadata, or with
    :func:`galaxy_counter.data.neighbors.simple_collate`-style stacking.
    """

    def __init__(self, base: GenericNeighborsDataset):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        f = self.base._open()
        row = int(self.base.anchor_rows[idx])
        a = self.base._prep(f["images_a"][row], self.base.survey_names[0])
        b = self.base._prep(f["images_b"][row], self.base.survey_names[1])
        return a, b, {"idx": int(idx), "row": row}
