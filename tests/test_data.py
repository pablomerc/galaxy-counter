import h5py
import numpy as np
import torch

from galaxy_counter.data.generic import GenericNeighborsDataset, compute_norm_stats
from galaxy_counter.data.neighbor_index import group_neighbors, sky_neighbors
from galaxy_counter.data.neighbors import NeighborsDataset, NeighborsSimpleDataset, collate_neighbors


def test_hsc_legacy_dataset_contract(hsc_h5):
    ds = NeighborsDataset(str(hsc_h5), max_neighbors=5)
    assert len(ds) == 12  # only source_type == 0 rows with neighbours in both surveys
    t0, g0, n0, m0 = ds[0]
    t1, g1, n1, m1 = ds[1]
    assert m0["anchor_survey"] == "hsc" and m1["anchor_survey"] == "legacy"  # parity rule
    for t, g, n in ((t0, g0, n0), (t1, g1, n1)):
        assert t.shape == g.shape == (4, 48, 48)   # HSC y band dropped
        assert n.ndim == 4 and n.shape[1:] == (4, 48, 48) and 1 <= len(n) <= 5
    batch = collate_neighbors([ds[i] for i in range(4)])
    targets, samegals, sameins, masks, meta = batch
    assert sameins.shape[:2] == masks.shape and masks.dtype == torch.bool
    assert all(int(masks[i].sum()) == meta[i]["num_same_instrument"] for i in range(4))


def test_simple_dataset_returns_catalogue_columns(hsc_h5):
    ds = NeighborsSimpleDataset(str(hsc_h5))
    hsc, leg, meta = ds[0]
    assert hsc.shape == leg.shape == (4, 48, 48)
    assert "legacy_PSFSIZE_G" in meta and "true_size" in meta


def test_generic_dataset_contract(generic_h5):
    norm = compute_norm_stats(str(generic_h5), num_samples=32)
    ds = GenericNeighborsDataset(str(generic_h5), max_neighbors=4, norm=norm)
    assert ds.survey_names == ("survey_a", "survey_b")
    assert len(ds) == 24
    with h5py.File(generic_h5) as f:
        has_a, has_b = f["has_a"][:], f["has_b"][:]
    for i in range(4):
        target, samegal, sameins, meta = ds[i]
        assert target.shape == samegal.shape == (3, 32, 32)
        assert meta["anchor_survey"] == ("survey_a" if i % 2 == 0 else "survey_b")
        rows = ds.neighbor_rows(i)
        assert meta["row"] not in rows
        assert (has_a if i % 2 == 0 else has_b)[rows].all()
    rnd = GenericNeighborsDataset(str(generic_h5), max_neighbors=4, norm=norm, random_neighbors=True)
    assert len(rnd.neighbor_rows(0)) == 4 and rnd[0][2].shape == (4, 3, 32, 32)
    labels = ds.labels(["true_size", "psf_a"])
    assert labels["true_size"].shape == (24,)


def test_sky_neighbors_stay_within_radius():
    rng = np.random.default_rng(0)
    ra = np.r_[rng.uniform(0, 0.01, 10), rng.uniform(5, 5.01, 10)]
    dec = rng.uniform(0, 0.01, 20)
    idx, dist = sky_neighbors(ra, dec, k=15, radius_deg=0.05)
    for i in range(20):
        nb = idx[i][idx[i] >= 0]
        assert i not in nb and len(nb) == 9          # the 9 others in the same clump
        assert ((nb < 10) == (i < 10)).all()
        assert np.all(np.diff(dist[i][: len(nb)]) >= 0)  # sorted by distance
    g = group_neighbors(np.repeat([0, 1], 10), k=3)
    assert (g >= 0).all() and all(((g[i] < 10) == (i < 10)).all() and i not in g[i] for i in range(20))


def test_checker_accepts_toy_and_flags_problems(generic_h5, tmp_path):
    import shutil

    from galaxy_counter.data.generic import check_generic_h5

    assert not [m for lvl, m in check_generic_h5(str(generic_h5)) if lvl == "error"]
    bad = tmp_path / "bad.h5"
    shutil.copy(generic_h5, bad)
    with h5py.File(bad, "r+") as f:
        nb = f["neighbor_idx_a"][:]
        nb[0, 0] = 0  # row 0 lists itself
        f["neighbor_idx_a"][...] = nb
    errors = [m for lvl, m in check_generic_h5(str(bad)) if lvl == "error"]
    assert any("themselves" in m for m in errors)


def test_save_generic_h5_round_trip(tmp_path):
    from galaxy_counter.data.generic import check_generic_h5, save_generic_h5
    from galaxy_counter.data.neighbor_index import group_neighbors

    rng = np.random.default_rng(0)
    n = 30
    imgs_a = rng.normal(size=(n, 2, 32, 32)).astype(np.float32)
    imgs_b = rng.normal(size=(n, 2, 32, 32)).astype(np.float32)
    group = np.repeat(np.arange(3), 10)
    path = save_generic_h5(tmp_path / "mine.h5", imgs_a, imgs_b, group_neighbors(group, k=4, seed=1),
                           group_neighbors(group, k=4, seed=2), survey_names=("left", "right"),
                           labels={"group": group, "z": rng.uniform(size=n)})
    assert not [m for lvl, m in check_generic_h5(str(path)) if lvl == "error"]
    ds = GenericNeighborsDataset(str(path), max_neighbors=3)
    assert ds.survey_names == ("left", "right") and len(ds) == n and ds[1][2].shape == (3, 2, 32, 32)
    assert set(ds.label_keys) == {"group", "z"}


def test_save_attrs_and_size_check(tmp_path):
    from galaxy_counter.data.generic import check_generic_h5, save_generic_h5

    n = 12
    imgs = np.zeros((n, 1, 36, 36), np.float32)
    nb = np.tile(np.arange(1, 4), (n, 1)) % n
    nb[np.arange(n)[:, None] == nb] = -1
    path = save_generic_h5(tmp_path / "odd.h5", imgs, imgs, nb, nb, attrs={"bands": "r", "pixel_scale": 0.2})
    with h5py.File(path) as f:
        assert f.attrs["bands"] == "r" and f.attrs["pixel_scale"] == 0.2
    assert any("divisible by 8" in m for lvl, m in check_generic_h5(str(path)) if lvl == "error")
