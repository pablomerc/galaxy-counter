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
