"""Small plotting helpers for multi-band images (used by the notebooks)."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch


def to_rgb(img, lo: float = 1.0, hi: float = 99.5, ref=None) -> np.ndarray:
    """(C, H, W) image -> (H, W, 3) array in [0, 1] for ``imshow``.

    Uses the first three channels (or repeats a single channel), reversed so that
    the reddest band is red. Each channel is scaled to the [lo, hi] percentiles of
    ``ref`` (default: the image itself); pass the same ``ref`` to compare images on
    one scale.
    """
    def arr(x):
        x = x.detach().cpu().float().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=np.float32)
        if x.shape[0] == 1:
            x = np.repeat(x, 3, axis=0)
        return x[:3][::-1]

    x, r = arr(img), arr(img if ref is None else ref)
    out = np.empty_like(x)
    for c in range(3):
        a, b = np.percentile(r[c], [lo, hi])
        out[c] = (x[c] - a) / (b - a + 1e-8)
    return np.clip(out.transpose(1, 2, 0), 0, 1)


def show_row(axes, images: Sequence, titles: Optional[Sequence[str]] = None, ref=None, fontsize: int = 9):
    """Draw images on a row of axes with optional titles; ``ref`` sets a shared scale."""
    titles = titles or [None] * len(images)
    for ax, im, t in zip(axes, images, titles):
        ax.imshow(to_rgb(im, ref=ref), origin="lower")
        ax.set_xticks([])
        ax.set_yticks([])
        if t:
            ax.set_title(t, fontsize=fontsize)


def moment_radius(img, floor: float = 0.0) -> float:
    """Flux-weighted RMS radius (pixels) of the band-summed image, counting pixels above ``floor``."""
    x = img.detach().cpu().float().numpy() if torch.is_tensor(img) else np.asarray(img, dtype=np.float32)
    x = x.sum(0) if x.ndim == 3 else x
    w = np.clip(x - floor, 0, None)
    h, wd = w.shape
    yy, xx = np.mgrid[:h, :wd]
    tot = w.sum() + 1e-12
    cy, cx = (w * yy).sum() / tot, (w * xx).sum() / tot
    return float(np.sqrt((w * ((yy - cy) ** 2 + (xx - cx) ** 2)).sum() / tot))
