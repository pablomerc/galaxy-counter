"""Shared fixtures: tiny toy surveys written once per test session."""

import warnings

import pytest
import torch

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_num_threads(2)

TINY_MODEL = dict(
    model_channels=32,  # the diffusers UNet uses GroupNorm(32): must be a multiple of 32
    channel_mult=(1, 2, 2, 2),
    layers_per_block=1,
    cross_attention_dim=8,
    num_integration_steps=2,
    num_sample_images=2,
    num_mse_images=4,
    num_umap_batches=0,
    lambda_geometric=0.0,
)


@pytest.fixture(scope="session")
def generic_h5(tmp_path_factory):
    from galaxy_counter.data.synthetic import write_generic_h5

    return write_generic_h5(tmp_path_factory.mktemp("toy") / "generic.h5", n_pairs=24, n_only_a=12,
                            n_only_b=12, n_fields=4, image_size=32, n_channels=3, seed=0)


@pytest.fixture(scope="session")
def hsc_h5(tmp_path_factory):
    from galaxy_counter.data.synthetic import write_hsc_legacy_h5

    return write_hsc_legacy_h5(tmp_path_factory.mktemp("toy") / "hsc_legacy.h5", n_pairs=12, n_only_hsc=12,
                               n_only_legacy=12, n_fields=3, raw_size=64, seed=0)


@pytest.fixture
def tiny_model_kwargs():
    return dict(TINY_MODEL)
