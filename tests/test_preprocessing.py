import torch

from galaxy_counter.data.preprocessing import RangeCompress, preprocess_image_v2
from galaxy_counter.data.transforms import zoom_legacy_image


def test_preprocess_shapes_and_crop():
    hsc = torch.rand(5, 160, 160) * 50
    leg = torch.rand(4, 160, 160)
    assert preprocess_image_v2(hsc, crop_size=48, survey="hsc").shape == (5, 48, 48)
    assert preprocess_image_v2(leg, crop_size=48, survey="legacy").shape == (4, 48, 48)
    assert preprocess_image_v2(hsc[None], crop_size=96, survey="hsc").shape == (1, 5, 96, 96)


def test_range_compress_round_trip():
    rc = RangeCompress()
    x = torch.linspace(-3, 3, 101)
    assert torch.allclose(rc.backward(rc.forward(x)), x, atol=1e-5)


def test_zoom_keeps_shape():
    x = torch.rand(4, 48, 48)
    assert zoom_legacy_image(x).shape == x.shape
    assert zoom_legacy_image(x[None]).shape == (1, 4, 48, 48)
