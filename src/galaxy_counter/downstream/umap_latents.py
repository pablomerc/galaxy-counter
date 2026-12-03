"""UMAP maps of the physics and instrument latent spaces (the paper's latent-space figure).

For each encoder, the embeddings of *both* views of every object (instrument A and
instrument B) go into one joint UMAP. Each object then appears twice in each panel,
once per instrument:

* **physics latent**: if the encoder ignores the instrument, the two views of an object
  land close together and the two instruments' clouds overlap;
* **instrument latent**: the two instruments form separate clouds (and, within an
  instrument, points spread by observing conditions).

A few objects are highlighted, with a line joining their two views. The figure also
reports the *pair distance ratio* per latent: mean distance between the two views of
the same object divided by the mean distance between views of random different
objects, in the full embedding space (not the 2-D map). Well below 1 = the latent
matches an object across instruments; about 1 or above = it does not.

Command line::

    # generic two-instrument file (galaxy_counter.data.generic layout)
    python -m galaxy_counter.downstream.umap_latents --checkpoint run.ckpt \\
        --data my_survey.h5 --layout generic --out outputs/umap.png --color-by true_size

    # the HSC x Legacy neighbours file
    python -m galaxy_counter.downstream.umap_latents --checkpoint base.ckpt \\
        --layout hsc_legacy --n 4096 --out outputs/umap_hsc_legacy.png --color-by legacy_PSFSIZE_G

Needs ``umap-learn`` (``pip install -e ".[viz]"``). The first call is slow (numba compiles).
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

from galaxy_counter import paths

# Colours of the paper figure.
SURVEY_COLORS = ("#e8c4a0", "#8eb8e8")
PAIR_COLORS = ("#70a845", "#9b7cc5", "#c85979")
PAIR_MARKERS = ("x", "s", "o", "^")


def pair_distance_ratio(emb_a: np.ndarray, emb_b: np.ndarray, seed: int = 0) -> float:
    """Mean ||a_i - b_i|| over mean ||a_i - b_perm(i)||: < 1 means matched views sit together."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(emb_a))
    paired = np.linalg.norm(emb_a - emb_b, axis=1).mean()
    unpaired = np.linalg.norm(emb_a - emb_b[perm], axis=1).mean()
    return float(paired / unpaired) if unpaired > 0 else float("nan")


def umap_2d(x: np.ndarray, n_neighbors: int = 15, min_dist: float = 0.1, seed: int = 42) -> np.ndarray:
    """2-D UMAP of the rows of ``x`` (the paper's settings: 15 neighbours, min_dist 0.1, euclidean)."""
    import umap

    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, n_components=2,
                        metric="euclidean", random_state=seed, n_jobs=1)
    return reducer.fit_transform(np.asarray(x, dtype=np.float32))


def latent_umaps(
    embeddings: Mapping[str, np.ndarray],
    survey_names: Sequence[str],
    seed: int = 42,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
) -> dict:
    """Joint UMAP per latent over both instruments' views.

    ``embeddings`` has keys ``physics_<name>`` and ``instrument_<name>`` for both survey
    names, each (N, F) with row i = the same object in every array (the output of
    :func:`galaxy_counter.downstream.embed.embed_generic_dataset` or :func:`embed_hsc_legacy`).

    Returns ``{"physics": (xy_a, xy_b), "instrument": (xy_a, xy_b), "ratios": {...}}``.
    """
    a, b = survey_names
    out: dict = {"ratios": {}, "survey_names": (a, b)}
    for latent in ("physics", "instrument"):
        ea, eb = embeddings[f"{latent}_{a}"], embeddings[f"{latent}_{b}"]
        xy = umap_2d(np.concatenate([ea, eb]), n_neighbors=n_neighbors, min_dist=min_dist, seed=seed)
        out[latent] = (xy[: len(ea)], xy[len(ea):])
        out["ratios"][latent] = pair_distance_ratio(ea, eb)
    return out


def plot_latent_umaps(
    umaps: Mapping,
    survey_labels: Optional[Sequence[str]] = None,
    n_pairs: int = 12,
    pair_seed: int = 0,
    color_by=None,
    color_label: Optional[str] = None,
    point_size: float = 6.0,
):
    """Figure with the physics and instrument maps side by side.

    Points are coloured by instrument, and ``n_pairs`` random objects are joined across
    instruments. With ``color_by`` (one value per object, or a pair ``(values_a, values_b)``
    for per-instrument properties such as each view's PSF), a second row colours the
    same maps by that property instead.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    a, b = umaps["survey_names"]
    labels = tuple(survey_labels) if survey_labels else (a, b)
    nrows = 2 if color_by is not None else 1
    fig, axes = plt.subplots(nrows, 2, figsize=(12, 5.4 * nrows), squeeze=False)
    n = len(umaps["physics"][0])
    rng = np.random.default_rng(pair_seed)
    pairs = rng.choice(n, size=min(n_pairs, n), replace=False)

    for col, latent in enumerate(("physics", "instrument")):
        xa, xb = umaps[latent]
        ratio = umaps["ratios"][latent]
        ax = axes[0, col]
        ax.scatter(*xa.T, s=point_size, c=SURVEY_COLORS[0], alpha=0.55, linewidths=0)
        ax.scatter(*xb.T, s=point_size, c=SURVEY_COLORS[1], alpha=0.55, linewidths=0)
        for j, i in enumerate(pairs):
            c, m = PAIR_COLORS[j % len(PAIR_COLORS)], PAIR_MARKERS[j % len(PAIR_MARKERS)]
            ax.plot([xa[i, 0], xb[i, 0]], [xa[i, 1], xb[i, 1]], color=c, lw=1.4, alpha=0.85, zorder=3)
            for p in (xa[i], xb[i]):
                ax.scatter(*p, marker=m, s=70, c=[c], edgecolors="black", linewidths=1.0, zorder=4)
        ax.set_title(f"{latent.capitalize()} latent space\n(pair distance ratio {ratio:.2f})")
        handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=SURVEY_COLORS[k],
                          markeredgecolor="black", markersize=7, label=labels[k]) for k in range(2)]
        handles.append(Line2D([0], [0], color=PAIR_COLORS[0], marker="o", markeredgecolor="black",
                              label="same object, both instruments"))
        ax.legend(handles=handles, loc="best", fontsize=8, framealpha=0.85)

        if color_by is not None:
            ax2 = axes[1, col]
            if isinstance(color_by, (tuple, list)) and len(color_by) == 2:
                vals = np.concatenate([np.asarray(color_by[0]), np.asarray(color_by[1])])
            else:
                vals = np.concatenate([color_by, color_by])
            lo, hi = np.nanpercentile(vals, [2, 98])
            sc = ax2.scatter(*np.concatenate([xa, xb]).T, s=point_size, c=vals, cmap="viridis",
                             vmin=lo, vmax=hi, alpha=0.7, linewidths=0)
            ax2.set_title(f"{latent.capitalize()} latent, coloured by {color_label or 'property'}")
            fig.colorbar(sc, ax=ax2, label=color_label)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
    fig.tight_layout()
    return fig


def embed_hsc_legacy(
    model,
    h5_path: str,
    n: int = 4096,
    seed: int = 0,
    label_keys: Sequence[str] = (),
    pooling: str = "flat",
    batch_size: int = 256,
    crop_size: int = 48,
):
    """Embeddings of both views of ``n`` random cross-matched objects of the HSC x Legacy file.

    Reads images in a few large sorted slices (fast on network filesystems) and applies the
    training preprocessing. Returns ``(embeddings, labels, rows)`` with embedding keys
    ``physics_hsc``, ``instrument_hsc``, ``physics_legacy``, ``instrument_legacy``.
    """
    import h5py
    import torch

    from galaxy_counter.data.neighbors import preprocess_raw_image
    from galaxy_counter.downstream.embed import encode

    with h5py.File(h5_path, "r") as f:
        anchors = np.flatnonzero(f["source_type"][:] == 0)
        rng = np.random.default_rng(seed)
        rows = np.sort(rng.choice(anchors, size=min(n, len(anchors)), replace=False))
        views = {"hsc": [], "legacy": []}
        for start in range(0, len(rows), 512):
            chunk = rows[start: start + 512]
            for survey in ("hsc", "legacy"):
                raw = f[f"images_{survey}"][chunk]
                views[survey].append(torch.stack([
                    preprocess_raw_image(im, survey, crop_size)[:4] for im in raw
                ]))
        labels = {k: f[k][:][rows] for k in label_keys}
    emb = {}
    for survey in ("hsc", "legacy"):
        phys, inst = encode(model, torch.cat(views[survey]), pooling=pooling, batch_size=batch_size)
        emb[f"physics_{survey}"], emb[f"instrument_{survey}"] = phys, inst
    return emb, labels, rows


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="UMAP maps of the physics and instrument latent spaces.")
    ap.add_argument("--checkpoint", required=True, help="model checkpoint (.ckpt)")
    ap.add_argument("--layout", choices=["generic", "hsc_legacy"], default="generic")
    ap.add_argument("--data", default=None, help="data file (default for hsc_legacy: paths 'neighbors_h5')")
    ap.add_argument("--n", type=int, default=4096, help="number of objects (each appears once per instrument)")
    ap.add_argument("--pooling", choices=["flat", "mean"], default="flat")
    ap.add_argument("--color-by", default=None, help="catalogue column for a second row of panels")
    ap.add_argument("--n-pairs", type=int, default=12, help="objects highlighted across instruments")
    ap.add_argument("--seed", type=int, default=0, help="seed for the object subset and highlighted pairs")
    ap.add_argument("--umap-seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="figure path (.png or .pdf); default <output_dir>/umap/umap_<layout>.png (paths key output_dir, ./outputs)")
    ap.add_argument("--save-npz", action="store_true", help="also save the UMAP coordinates and ratios next to the figure")
    ap.add_argument("--device", default=None, help="cpu / cuda (default: cuda if available)")
    args = ap.parse_args(argv)

    import torch

    from galaxy_counter.downstream.embed import embed_generic_dataset, load_model

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint).to(device)
    keys = [args.color_by] if args.color_by else []
    if args.layout == "generic":
        from galaxy_counter.data.generic import GenericNeighborsDataset, compute_norm_stats

        if not args.data:
            ap.error("--data is required for --layout generic")
        ds = GenericNeighborsDataset(args.data, norm=compute_norm_stats(args.data))
        rng = np.random.default_rng(args.seed)
        n = min(args.n, len(ds))
        pick = np.sort(rng.choice(len(ds), size=n, replace=False))
        emb = embed_generic_dataset(model, ds, pooling=args.pooling, indices=pick)
        labels = {k: v[pick] for k, v in ds.labels(keys).items()} if keys else {}
        names = ds.survey_names
    else:
        data = args.data or str(paths.require("neighbors_h5"))
        emb, labels, _ = embed_hsc_legacy(model, data, n=args.n, seed=args.seed, label_keys=keys, pooling=args.pooling)
        names = ("hsc", "legacy")

    umaps = latent_umaps(emb, names, seed=args.umap_seed)
    pretty = {"hsc": "HSC", "legacy": "Legacy"}
    fig = plot_latent_umaps(umaps, [pretty.get(x, x) for x in names], n_pairs=args.n_pairs, pair_seed=args.seed,
                            color_by=labels.get(args.color_by) if args.color_by else None, color_label=args.color_by)
    out = Path(args.out or Path(paths.get("output_dir")) / "umap" / f"umap_{args.layout}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved {out}")
    print("pair distance ratios:", {k: round(v, 3) for k, v in umaps["ratios"].items()})
    if args.save_npz:
        a, b = names
        np.savez(out.with_suffix(".npz"),
                 **{f"{lat}_{s}": umaps[lat][j] for lat in ("physics", "instrument") for j, s in enumerate((a, b))},
                 ratio_physics=umaps["ratios"]["physics"], ratio_instrument=umaps["ratios"]["instrument"])
        print(f"saved {out.with_suffix('.npz')}")


if __name__ == "__main__":
    main()
