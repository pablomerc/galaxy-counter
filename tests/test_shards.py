import torch

from galaxy_counter.data import shards_merge, shards_save
from galaxy_counter.data.neighbors import NeighborsPrecomputedDataset


def test_save_merge_load(hsc_h5, tmp_path):
    out = tmp_path / "shards"
    shards_save.main(["--source", str(hsc_h5), "--out-dir", str(out), "--batch-size", "4",
                      "--chunks-per-file", "1", "--num-workers", "0"])
    shards_merge.main(["--in-dir", str(out), "--out-dir", str(out)])
    ds = NeighborsPrecomputedDataset(str(out / "train_neighbors.vds"))
    assert len(ds) == 8  # 12 anchors in 3 shards of 4; the last shard is the val VDS
    target, samegal, sameins, mask, meta = ds[0]
    assert target.shape == (4, 48, 48) and sameins.shape == (5, 4, 48, 48) and mask.dtype == torch.bool
    assert meta["anchor_survey"] in ("hsc", "legacy")
