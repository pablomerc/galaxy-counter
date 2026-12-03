"""Toy two-instrument galaxy surveys for tutorials and tests.

The toy data has the structure the method relies on, and nothing else:

* every object has **physics**: a size, an axis ratio, an orientation, a flux
  and a colour. Both instruments see the same physics;
* the sky is split into fields, and in each field each instrument has its own
  **observing conditions**: PSF width and noise level. Every object in a field
  shares them.

Each instrument therefore sees every object blurred by its own PSF and with its
own noise. Objects in the same field share conditions, so they are the
"same-instrument neighbours". A model that disentangles well should encode
size/shape/colour in the physics latent and PSF/noise in the instrument latent.
Every true parameter is written to the file, so you can check this with
probes.

Two writers:

* :func:`write_generic_h5`: the generic layout read by
  :class:`galaxy_counter.data.generic.GenericNeighborsDataset` (small images,
  any number of channels). Start here for your own data.
* :func:`write_hsc_legacy_h5`: a miniature of the real HSC x Legacy neighbours
  file (raw 5-band HSC and 4-band Legacy stamps in survey flux units, ``source_type``,
  ``neighbor_idx_hsc/legacy`` and catalogue columns with the real names), read by
  :class:`galaxy_counter.data.neighbors.NeighborsDataset`.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from galaxy_counter.data.neighbor_index import sky_neighbors

HSC_PIXEL_SCALE = 0.168  # arcsec / pixel
LEGACY_PIXEL_SCALE = 0.262
HSC_TO_LEGACY_FLUX = 10.0 ** ((27.0 - 22.5) / 2.5)  # HSC zeropoint 27 vs Legacy 22.5
FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


def render_galaxy(
    image_size: int,
    sigma_px: float,
    axis_ratio: float,
    theta: float,
    amplitudes: np.ndarray,
    psf_sigma_px: float,
    noise_sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """One noisy (C, H, W) stamp: an elliptical Gaussian galaxy convolved with a Gaussian PSF.

    ``amplitudes[c]`` is the total flux in channel ``c``.
    """
    # Covariance of the intrinsic profile (major/minor sigma), rotated, plus the PSF.
    s_maj2, s_min2 = sigma_px**2 / axis_ratio, sigma_px**2 * axis_ratio
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]])
    cov = rot @ np.diag([s_maj2, s_min2]) @ rot.T + psf_sigma_px**2 * np.eye(2)
    inv = np.linalg.inv(cov)
    norm = 1.0 / (2.0 * np.pi * np.sqrt(np.linalg.det(cov)))

    coords = np.arange(image_size) - (image_size - 1) / 2.0
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    q = inv[0, 0] * xx**2 + 2 * inv[0, 1] * xx * yy + inv[1, 1] * yy**2
    profile = norm * np.exp(-0.5 * q)  # integrates to 1

    img = amplitudes[:, None, None] * profile[None]
    img = img + rng.normal(0.0, noise_sigma, size=img.shape)
    return img.astype(np.float32)


def _sky_layout(n_rows: int, n_fields: int, rng: np.random.Generator):
    """Fields 1 deg apart along the equator; objects within 0.02 deg of the field centre."""
    field = rng.integers(0, n_fields, size=n_rows)
    ra = field * 1.0 + rng.uniform(-0.02, 0.02, size=n_rows)
    dec = rng.uniform(-0.02, 0.02, size=n_rows)
    return field, ra, dec


def _physics(n_rows: int, rng: np.random.Generator):
    return {
        "true_size": rng.uniform(1.5, 3.5, n_rows),          # Gaussian sigma, in instrument-A pixels
        "true_axis_ratio": rng.uniform(0.35, 1.0, n_rows),
        "true_theta": rng.uniform(0.0, np.pi, n_rows),
        "true_log_flux": rng.uniform(1.5, 2.0, n_rows),       # log10 total flux (arbitrary units)
        "true_colour": rng.uniform(-0.4, 0.4, n_rows),        # SED slope across channels
    }


def _amplitudes(log_flux: float, colour: float, n_channels: int) -> np.ndarray:
    c = np.arange(n_channels) - (n_channels - 1) / 2.0
    w = np.exp(colour * c)
    return (10.0**log_flux) * w / w.sum() * n_channels


def write_generic_h5(
    path: str | Path,
    n_pairs: int = 1000,
    n_only_a: int = 500,
    n_only_b: int = 500,
    n_fields: int = 40,
    image_size: int = 32,
    n_channels: int = 3,
    max_neighbors: int = 10,
    survey_names: tuple[str, str] = ("survey_a", "survey_b"),
    asinh_softening: float | None = 0.1,
    seed: int = 0,
) -> Path:
    """Write a toy survey in the generic layout (see ``galaxy_counter.data.generic``).

    Images are stored *preprocessed*, like real data should be: with
    ``asinh_softening=s`` each pixel becomes ``s * arcsinh(x / s)``, which keeps faint
    structure and noise linear and compresses bright cores (the real pipeline does the
    same with ``RangeCompress``). Without it, bright compact galaxies reach tens of
    standard deviations and training is unstable. ``None`` stores linear fluxes.

    Rows ``[0, n_pairs)`` have both views; then ``n_only_a`` rows seen only by A and
    ``n_only_b`` rows seen only by B (they serve as neighbours). Instrument B has a
    wider PSF and different noise than A, and B pixels are 1.3x larger than A pixels.
    """
    rng = np.random.default_rng(seed)
    n = n_pairs + n_only_a + n_only_b
    has_a = np.zeros(n, bool)
    has_b = np.zeros(n, bool)
    has_a[: n_pairs + n_only_a] = True
    has_b[:n_pairs] = True
    has_b[n_pairs + n_only_a :] = True

    field, ra, dec = _sky_layout(n, n_fields, rng)
    phys = _physics(n, rng)
    cond = {
        # Signal-dominated on purpose: if pixel noise dominates the target variance, the
        # flow-matching loss barely rewards using the physics encoder.
        "psf_a": rng.uniform(0.5, 2.0, n_fields),
        "psf_b": rng.uniform(1.0, 3.0, n_fields),
        "noise_a": rng.uniform(0.005, 0.03, n_fields),
        "noise_b": rng.uniform(0.01, 0.06, n_fields),
    }
    pixel_ratio_b = 1.0 / 1.3  # a size of s A-pixels is s * pixel_ratio_b B-pixels

    images_a = np.zeros((n, n_channels, image_size, image_size), np.float32)
    images_b = np.zeros_like(images_a)
    for i in range(n):
        amps = _amplitudes(phys["true_log_flux"][i], phys["true_colour"][i], n_channels)
        args = (phys["true_axis_ratio"][i], phys["true_theta"][i], amps)
        if has_a[i]:
            images_a[i] = render_galaxy(image_size, phys["true_size"][i], *args,
                                        cond["psf_a"][field[i]], cond["noise_a"][field[i]], rng)
        if has_b[i]:
            images_b[i] = render_galaxy(image_size, phys["true_size"][i] * pixel_ratio_b, *args,
                                        cond["psf_b"][field[i]], cond["noise_b"][field[i]], rng)

    if asinh_softening is not None:
        images_a = (asinh_softening * np.arcsinh(images_a / asinh_softening)).astype(np.float32)
        images_b = (asinh_softening * np.arcsinh(images_b / asinh_softening)).astype(np.float32)

    nb_a, _ = sky_neighbors(ra, dec, max_neighbors, radius_deg=0.05, candidate_mask=has_a)
    nb_b, _ = sky_neighbors(ra, dec, max_neighbors, radius_deg=0.05, candidate_mask=has_b)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["survey_names"] = list(survey_names)
        f.attrs["description"] = "galaxy-counter toy survey (galaxy_counter.data.synthetic.write_generic_h5)"
        f.attrs["asinh_softening"] = -1.0 if asinh_softening is None else float(asinh_softening)
        f.create_dataset("images_a", data=images_a)
        f.create_dataset("images_b", data=images_b)
        f.create_dataset("has_a", data=has_a)
        f.create_dataset("has_b", data=has_b)
        f.create_dataset("neighbor_idx_a", data=nb_a)
        f.create_dataset("neighbor_idx_b", data=nb_b)
        f.create_dataset("ra", data=ra.astype(np.float32))
        f.create_dataset("dec", data=dec.astype(np.float32))
        f.create_dataset("field", data=field.astype(np.int32))
        for k, v in phys.items():
            f.create_dataset(k, data=v.astype(np.float32))
        for k, v in cond.items():  # per-object copy of the field conditions
            f.create_dataset(k, data=v[field].astype(np.float32))
    return path


def write_hsc_legacy_h5(
    path: str | Path,
    n_pairs: int = 32,
    n_only_hsc: int = 32,
    n_only_legacy: int = 32,
    n_fields: int = 4,
    raw_size: int = 64,
    max_neighbors: int = 20,
    seed: int = 0,
) -> Path:
    """Write a miniature of the HSC x Legacy neighbours file used in the paper.

    Same keys, dtypes and units as the real file (``images_hsc`` (N, 5, S, S) in HSC
    flux units with zeropoint 27, ``images_legacy`` (N, 4, S, S) in nanomaggies,
    ``source_type`` 0 = both / 1 = HSC only / 2 = Legacy only, ``neighbor_idx_*``,
    and catalogue columns such as ``legacy_PSFSIZE_G`` and ``hsc_i_variance_value``),
    but tiny. The real stamps are 160x160; any ``raw_size >= 48`` works with the
    48x48 pipeline.
    """
    rng = np.random.default_rng(seed)
    n = n_pairs + n_only_hsc + n_only_legacy
    source_type = np.zeros(n, np.int8)
    source_type[n_pairs : n_pairs + n_only_hsc] = 1
    source_type[n_pairs + n_only_hsc :] = 2
    has_hsc = source_type != 2
    has_leg = source_type != 1

    field, ra, dec = _sky_layout(n, n_fields, rng)
    phys = _physics(n, rng)
    # Observing conditions per field. PSF sigmas in each survey's own pixels.
    psf_hsc = rng.uniform(2.0, 3.5, n_fields)       # ~0.55-1.0 arcsec FWHM
    psf_leg = rng.uniform(1.6, 2.6, n_fields)       # ~1.0-1.6 arcsec FWHM
    noise_leg = rng.uniform(0.003, 0.015, n_fields)  # nanomaggies / pixel
    noise_hsc = rng.uniform(0.002, 0.008, n_fields) * HSC_TO_LEGACY_FLUX
    nobs = rng.integers(1, 6, size=(n_fields, 4))

    ratio = HSC_PIXEL_SCALE / LEGACY_PIXEL_SCALE  # an HSC-pixel size in Legacy pixels
    images_hsc = np.zeros((n, 5, raw_size, raw_size), np.float32)
    images_leg = np.zeros((n, 4, raw_size, raw_size), np.float32)
    for i in range(n):
        amps_leg = _amplitudes(phys["true_log_flux"][i] - 0.5, phys["true_colour"][i], 5)  # nanomaggies
        args = (phys["true_axis_ratio"][i], phys["true_theta"][i])
        size_hsc = phys["true_size"][i] * 1.5  # HSC pixels are small: make galaxies a few px across
        if has_hsc[i]:
            images_hsc[i] = render_galaxy(raw_size, size_hsc, *args, amps_leg * HSC_TO_LEGACY_FLUX,
                                          psf_hsc[field[i]], noise_hsc[field[i]], rng)
        if has_leg[i]:
            images_leg[i] = render_galaxy(raw_size, size_hsc * ratio, *args, amps_leg[:4],
                                          psf_leg[field[i]], noise_leg[field[i]], rng)

    nb_hsc, d_hsc = sky_neighbors(ra, dec, max_neighbors, radius_deg=0.05, candidate_mask=has_hsc)
    nb_leg, d_leg = sky_neighbors(ra, dec, max_neighbors, radius_deg=0.05, candidate_mask=has_leg)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs.update({
            "description": "galaxy-counter toy HSC x Legacy file (galaxy_counter.data.synthetic.write_hsc_legacy_h5)",
            "n_crossmatch": n_pairs, "n_hsc_neighbors": n_only_hsc, "n_legacy_neighbors": n_only_legacy,
            "n_total": n, "max_neighbors": max_neighbors, "neighbor_radius_deg": 0.05,
        })
        f.create_dataset("images_hsc", data=images_hsc)
        f.create_dataset("images_legacy", data=images_leg)
        f.create_dataset("source_type", data=source_type)
        f.create_dataset("neighbor_idx_hsc", data=nb_hsc)
        f.create_dataset("neighbor_idx_legacy", data=nb_leg)
        f.create_dataset("neighbor_dist_hsc", data=d_hsc)
        f.create_dataset("neighbor_dist_legacy", data=d_leg)
        f.create_dataset("ra", data=ra.astype(np.float32))
        f.create_dataset("dec", data=dec.astype(np.float32))
        for k, v in phys.items():
            f.create_dataset(k, data=v.astype(np.float32))
        # Instrument columns with the real catalogue names (see downstream.prepare_embeddings).
        for b in "girz":
            f.create_dataset(f"hsc_{b}_sdssshape_psf_shape11", data=(psf_hsc[field] ** 2).astype(np.float32))
            f.create_dataset(f"hsc_{b}_sdssshape_psf_shape22", data=(psf_hsc[field] ** 2).astype(np.float32))
        for b in "irz":
            f.create_dataset(f"hsc_{b}_variance_value", data=(noise_hsc[field] ** 2).astype(np.float32))
        for j, b in enumerate("GRIZ"):
            fwhm = FWHM_PER_SIGMA * psf_leg[field] * LEGACY_PIXEL_SCALE
            f.create_dataset(f"legacy_PSFSIZE_{b}", data=fwhm.astype(np.float32))
            f.create_dataset(f"legacy_PSFDEPTH_{b}", data=(1.0 / noise_leg[field] ** 2).astype(np.float32))
            f.create_dataset(f"legacy_GALDEPTH_{b}", data=(0.5 / noise_leg[field] ** 2).astype(np.float32))
            f.create_dataset(f"legacy_NOBS_{b}", data=nobs[field, j].astype(np.int16))
    return path


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Write a toy two-instrument survey.")
    ap.add_argument("--out", default="outputs/toy/toy_survey.h5", help="output HDF5 path")
    ap.add_argument("--layout", choices=["generic", "hsc_legacy"], default="generic")
    ap.add_argument("--n-pairs", type=int, default=None, help="objects seen by both instruments")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.layout == "generic":
        kw = {} if args.n_pairs is None else {"n_pairs": args.n_pairs}
        out = write_generic_h5(args.out, seed=args.seed, **kw)
    else:
        kw = {} if args.n_pairs is None else {"n_pairs": args.n_pairs}
        out = write_hsc_legacy_h5(args.out, seed=args.seed, **kw)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
