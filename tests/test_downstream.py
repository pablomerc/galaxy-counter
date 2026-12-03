import numpy as np
import torch

from galaxy_counter.data.generic import GenericNeighborsDataset
from galaxy_counter.downstream.embed import embed_generic_dataset, encode
from galaxy_counter.downstream.probe import probe_table, r2_probe
from galaxy_counter.models.flow_matching import ConditionalFlowMatchingModule


def test_probe_recovers_a_linear_signal():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 6))
    y = x @ np.array([1.0, -2.0, 0.5, 0, 0, 0]) + 0.05 * rng.normal(size=400)
    assert r2_probe(x, y, kind="ridge") > 0.95
    assert r2_probe(rng.normal(size=(400, 6)), y, kind="ridge") < 0.2
    table = probe_table({"good": x}, {"y": y}, kind="ridge")
    assert table.loc["y", "good"] > 0.95


def test_embeddings_for_both_views(generic_h5, tiny_model_kwargs):
    torch.manual_seed(0)
    model = ConditionalFlowMatchingModule(in_channels=3, cond_channels=3, image_size=32, **tiny_model_kwargs).eval()
    phys, inst = encode(model, torch.randn(5, 3, 32, 32), pooling="flat", batch_size=2)
    assert phys.shape == inst.shape == (5, 8)
    ds = GenericNeighborsDataset(str(generic_h5), norm=None)
    emb = embed_generic_dataset(model, ds, max_items=6)
    assert emb["physics_survey_a"].shape == (6, 8) and emb["instrument_survey_b"].shape == (6, 8)
    assert len(emb["rows"]) == 6


def test_latent_umap_figure(generic_h5, tiny_model_kwargs, tmp_path):
    import pytest

    pytest.importorskip("umap")
    from galaxy_counter.downstream.umap_latents import latent_umaps, pair_distance_ratio, plot_latent_umaps

    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 8))
    assert pair_distance_ratio(x, x) == 0.0
    assert 0.8 < pair_distance_ratio(x, rng.normal(size=(40, 8))) < 1.2

    torch.manual_seed(0)
    model = ConditionalFlowMatchingModule(in_channels=3, cond_channels=3, image_size=32, **tiny_model_kwargs).eval()
    ds = GenericNeighborsDataset(str(generic_h5), norm=None)
    emb = embed_generic_dataset(model, ds, indices=[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22])
    assert emb["physics_survey_a"].shape == (12, 8) and list(emb["rows"]) == list(ds.anchor_rows[[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]])
    umaps = latent_umaps(emb, ds.survey_names, n_neighbors=5)
    assert umaps["physics"][0].shape == (12, 2) and set(umaps["ratios"]) == {"physics", "instrument"}
    fig = plot_latent_umaps(umaps, n_pairs=3, color_by=np.arange(12.0), color_label="index")
    fig.savefig(tmp_path / "umap.png")
    assert (tmp_path / "umap.png").stat().st_size > 0


def test_probe_variants_read_their_own_embeddings(tmp_path):
    """The 'random' probe variant must use the *_random arrays (it used to re-use *_untrained)."""
    from galaxy_counter.downstream import prepare_embeddings as pa
    from galaxy_counter.downstream.train_probes import load_h5_variants

    rng = np.random.default_rng(0)
    mk = lambda v: {k: np.full((10, 4), v, np.float32) for k in pa.EMBEDDING_NAMES}  # noqa: E731
    labels = {"y": rng.normal(size=10).astype(np.float32)}
    path = tmp_path / "downstream_neighbors_x.h5"
    pa.save_downstream_h5_all_variants(path, mk(1.0), mk(2.0), mk(3.0), labels, ["y"])
    out = load_h5_variants(path, "hsc_encoder1", "hsc_encoder2")
    assert [float(out[v][0][0, 0]) for v in ("real", "untrained", "random")] == [1.0, 2.0, 3.0]


def test_untrained_twin_is_seeded_and_matches_architecture(tiny_model_kwargs):
    from galaxy_counter.downstream.prepare_embeddings import _load_untrained_model

    hp = dict(in_channels=3, cond_channels=3, image_size=32, **dict(tiny_model_kwargs, lambda_geometric=0.3))
    a = _load_untrained_model(hparams=hp, seed=7)
    b = _load_untrained_model(hparams=hp, seed=7)
    assert a.image_size == 32 and a.lambda_geometric == 0.0  # no geomloss needed
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
