"""Combine shard files into HDF5 Virtual Datasets (VDS): one for training, one for validation.

A VDS is a thin index file: no data is copied, h5py reads through it as if it
were one big file. Usage::

    python -m galaxy_counter.data.shards_merge --in-dir /data/neighbor_batches --out-dir /data

writes ``train_neighbors.vds`` (all shards but the last) and ``val_neighbors.vds``
(the last shard). Point ``precomputed_h5`` (configs/paths.yaml) at the train VDS.
The training script makes its own validation split from it (``data.val_ratio``),
so the val VDS is only needed for separate evaluations. Shard paths are stored
as absolute paths, so do not move the shards after merging.
"""

import glob
import os

import h5py
from tqdm import tqdm

def create_vds(files, output_path):
    """Create a Virtual Dataset that concatenates *files* along the row axis."""
    print(f"Creating VDS {output_path} from {len(files)} files ...")

    with h5py.File(files[0], "r") as f0:
        keys   = list(f0.keys())
        shapes = {k: f0[k].shape[1:] for k in keys}
        dtypes = {k: f0[k].dtype     for k in keys}

    total_rows = 0
    sources = []
    for fn in tqdm(files, desc="Scanning shards"):
        with h5py.File(fn, "r") as f:
            rows = f["targets"].shape[0]
            sources.append((fn, rows))
            total_rows += rows

    print(f"  Total samples: {total_rows}")

    layouts = {
        k: h5py.VirtualLayout(shape=(total_rows,) + shapes[k], dtype=dtypes[k])
        for k in keys
    }

    current_idx = 0
    for fn, rows in tqdm(sources, desc="Mapping VDS"):
        for k in keys:
            vsource = h5py.VirtualSource(fn, k, shape=(rows,) + shapes[k])
            layouts[k][current_idx : current_idx + rows] = vsource
        current_idx += rows

    with h5py.File(output_path, "w", libver="latest") as f:
        for k, layout in layouts.items():
            f.create_virtual_dataset(k, layout)

    print(f"  Saved {output_path}")


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Merge neighbour shards into train/val VDS files.")
    ap.add_argument("--in-dir", required=True, help="directory with neighbors_shard_*.h5")
    ap.add_argument("--out-dir", required=True, help="where to write train_neighbors.vds / val_neighbors.vds")
    args = ap.parse_args(argv)
    INPUT_DIR, OUTPUT_DIR = args.in_dir, args.out_dir

    files = sorted(os.path.abspath(f) for f in glob.glob(os.path.join(INPUT_DIR, "neighbors_shard_*.h5"))
                   if not f.endswith("_recovery.h5"))
    if len(files) < 2:
        raise FileNotFoundError(f"Need at least 2 shard files in {INPUT_DIR} (found {len(files)})")

    print(f"Found {len(files)} shards.")

    train_files = files[:-1]
    val_files   = files[-1:]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    create_vds(train_files, os.path.join(OUTPUT_DIR, "train_neighbors.vds"))
    create_vds(val_files,   os.path.join(OUTPUT_DIR, "val_neighbors.vds"))


if __name__ == "__main__":
    main()
