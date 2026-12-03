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


def save_generic_h5(
    path,
    images_a: np.ndarray,
    images_b: np.ndarray,
    neighbor_idx_a: np.ndarray,
    neighbor_idx_b: np.ndarray,
    has_a: Optional[np.ndarray] = None,
    has_b: Optional[np.ndarray] = None,
    survey_names: Sequence[str] = ("a", "b"),
    labels: Optional[dict[str, np.ndarray]] = None,
    attrs: Optional[dict] = None,
):
    """Write arrays in the generic layout (one row per object) and return the path.

    ``images_a`` / ``images_b`` are (N, C, H, W) preprocessed images (zeros where an
    instrument did not observe the object, with ``has_a`` / ``has_b`` False there);
    ``neighbor_idx_*`` are (N, K) row indices with -1 padding (see
    :mod:`galaxy_counter.data.neighbor_index`); ``labels`` are (N,) catalogue columns;
    ``attrs`` are extra file attributes (bands, pixel scales, units, preprocessing settings).
    Run :func:`check_generic_h5` on the result.
    """
    from pathlib import Path

    n = len(images_a)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["survey_names"] = [str(x) for x in survey_names]
        for key, value in (attrs or {}).items():
            f.attrs[key] = value
        f.create_dataset("images_a", data=np.asarray(images_a, dtype=np.float32))
        f.create_dataset("images_b", data=np.asarray(images_b, dtype=np.float32))
        f.create_dataset("neighbor_idx_a", data=np.asarray(neighbor_idx_a, dtype=np.int64))
        f.create_dataset("neighbor_idx_b", data=np.asarray(neighbor_idx_b, dtype=np.int64))
        f.create_dataset("has_a", data=np.ones(n, bool) if has_a is None else np.asarray(has_a, bool))
        f.create_dataset("has_b", data=np.ones(n, bool) if has_b is None else np.asarray(has_b, bool))
        for key, values in (labels or {}).items():
            values = np.asarray(values)
            if values.shape != (n,):
                raise ValueError(f"label {key!r} must have shape ({n},), got {values.shape}")
            f.create_dataset(key, data=values)
    return path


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


def check_generic_h5(h5_path: str, sample: int = 256) -> list[tuple[str, str]]:
    """Check a file against the generic layout. Returns a list of (level, message).

    ``level`` is "error" (training will fail or be wrong), "warning" or "info".
    Run from the command line with ``python -m galaxy_counter.data.generic --check FILE``.
    """
    out: list[tuple[str, str]] = []
    err = lambda m: out.append(("error", m))  # noqa: E731
    warn = lambda m: out.append(("warning", m))  # noqa: E731
    info = lambda m: out.append(("info", m))  # noqa: E731

    with h5py.File(h5_path, "r") as f:
        missing = [k for k in ("images_a", "images_b", "neighbor_idx_a", "neighbor_idx_b") if k not in f]
        if missing:
            err(f"missing datasets: {missing}")
            return out
        sa, sb = f["images_a"].shape, f["images_b"].shape
        if len(sa) != 4:
            err(f"images_a must be (N, C, H, W); got {sa}")
            return out
        if sa != sb:
            err(f"images_a {sa} and images_b {sb} must have the same shape (same N, channels and size)")
            return out
        n, c, h, w = sa
        if h != w:
            err(f"images must be square; got {h}x{w}")
        info(f"{n} rows, {c} channels, {h}x{w} pixels -> model in_channels=cond_channels={c}, image_size={h}")
        if h % 8:
            err(f"image size {h} must be divisible by 8 (the UNet halves it three times)")
        if h < 32:
            warn(f"{h}x{h} images give the ResNet-18 encoder a 1x1 map (1 token); 32-48 px is the tested range")

        has = {}
        for key in ("a", "b"):
            has[key] = f[f"has_{key}"][:].astype(bool) if f"has_{key}" in f else np.ones(n, bool)
            if f"has_{key}" not in f:
                info(f"no has_{key}: assuming every row has an instrument-{key.upper()} image")
        names = f.attrs.get("survey_names", None)
        if names is None:
            info("no survey_names attribute: instruments will be called 'a' and 'b'")
        elif len(names) != 2 or names[0] == names[1]:
            err(f"survey_names must be two different names; got {list(names)}")

        for key in ("a", "b"):
            nb = f[f"neighbor_idx_{key}"][:]
            if nb.ndim != 2 or nb.shape[0] != n:
                err(f"neighbor_idx_{key} must be (N, K) with N={n}; got {nb.shape}")
                continue
            if nb.dtype.kind not in "iu":
                err(f"neighbor_idx_{key} must be integer; got {nb.dtype}")
                continue
            valid = nb >= 0
            if (nb < -1).any() or (nb >= n).any():
                err(f"neighbor_idx_{key} has values outside [-1, {n - 1}]")
                continue
            rows = np.repeat(np.arange(n)[:, None], nb.shape[1], axis=1)
            if (valid & (nb == rows)).any():
                err(f"neighbor_idx_{key}: some rows list themselves as a neighbour")
            if valid.any() and not has[key][nb[valid]].all():
                err(f"neighbor_idx_{key} points to rows without an instrument-{key.upper()} image (has_{key} False)")
            counts = valid.sum(1)
            info(f"neighbor_idx_{key}: K={nb.shape[1]} slots, median {int(np.median(counts))} valid neighbours per row")

        good = has["a"] & has["b"]
        for key in ("a", "b"):
            good &= (f[f"neighbor_idx_{key}"][:] >= 0).any(axis=1)
        n_anchor = int(good.sum())
        (info if n_anchor else err)(f"{n_anchor} training anchors (both views + neighbours on both sides)")

        rng = np.random.default_rng(0)
        for key in ("a", "b"):
            rows_k = np.flatnonzero(has[key])
            if len(rows_k) == 0:
                err(f"no rows have an instrument-{key.upper()} image")
                continue
            pick = np.sort(rng.choice(rows_k, size=min(sample, len(rows_k)), replace=False))
            x = f[f"images_{key}"][pick]
            if not np.isfinite(x).all():
                err(f"images_{key} contains NaN or inf (checked {len(pick)} rows); replace them before training")
            else:
                info(f"images_{key}: mean {x.mean():.3g}, std {x.std():.3g} over {len(pick)} rows")

        labels = [k for k, d in f.items() if isinstance(d, h5py.Dataset) and d.shape == (n,)
                  and k not in ("has_a", "has_b") and d.dtype.kind in "iufb"]
        info(f"{len(labels)} catalogue columns usable as probe labels" + (f": {labels[:12]}" if labels else ""))
    return out


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Check a file in the generic two-instrument layout.")
    ap.add_argument("--check", required=True, metavar="FILE")
    args = ap.parse_args(argv)
    report = check_generic_h5(args.check)
    for level, msg in report:
        print(f"[{level:7s}] {msg}")
    n_err = sum(level == "error" for level, _ in report)
    print("OK" if n_err == 0 else f"{n_err} error(s)")
    raise SystemExit(1 if n_err else 0)


if __name__ == "__main__":
    main()
