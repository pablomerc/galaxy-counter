"""Pre-bake training batches into compressed HDF5 shards (fast sequential reads).

Reading neighbour images at random positions of a large HDF5 file is slow. This
script iterates once over a neighbours dataset (with several DataLoader workers)
and writes the already preprocessed, already padded batches into shard files of
``--chunks-per-file`` batches each. Training then reads them sequentially with
``NeighborsPrecomputedDataset`` (``data.mode: precomputed``).

Usage::

    python -m galaxy_counter.data.shards_save --source /data/neighbours_v2.h5 \
        --out-dir /data/neighbor_batches --max-neighbors 5
    python -m galaxy_counter.data.shards_merge --in-dir /data/neighbor_batches --out-dir /data

``--mode generic`` pre-bakes a file in the generic layout instead
(``galaxy_counter.data.generic``).

Output files are ``neighbors_shard_0000.h5``, ``neighbors_shard_0001.h5``, ... with
datasets ``targets (N,C,H,W)``, ``samegals (N,C,H,W)``, ``sameins (N,K,C,H,W)``
(zero-padded to ``K = --max-neighbors``), ``neighbor_masks (N,K)`` and
``meta_idx``, ``meta_num_same_instrument``, ``meta_survey``. If the run crashes,
the current buffer is written as ``neighbors_shard_XXXX_recovery.h5``.
"""

import os
import sys
import traceback
from datetime import datetime

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from galaxy_counter import paths
from galaxy_counter.data.neighbors import NeighborsDataset, collate_neighbors

def save_shard(shard_idx, buffer, save_dir, global_max_neighbors):
    """Write a buffered list of batches to a single HDF5 shard file."""
    if not buffer:
        return

    filename = os.path.join(save_dir, f"neighbors_shard_{shard_idx:04d}.h5")

    all_targets  = torch.cat([b[0] for b in buffer], dim=0).numpy()
    all_samegals = torch.cat([b[1] for b in buffer], dim=0).numpy()

    # Pad each batch's neighbor dimension to the global maximum before concat.
    all_sameins_list = []
    all_masks_list   = []
    for b in buffer:
        neigh_tensor = b[2]  # (B, N_loc, C, H, W)
        mask_tensor  = b[3]  # (B, N_loc)
        B, N_loc, C, H, W = neigh_tensor.shape

        pad_n = global_max_neighbors - N_loc
        if pad_n > 0:
            new_neigh = torch.zeros((B, global_max_neighbors, C, H, W), dtype=neigh_tensor.dtype)
            new_neigh[:, :N_loc] = neigh_tensor
            new_mask = torch.zeros((B, global_max_neighbors), dtype=mask_tensor.dtype)
            new_mask[:, :N_loc] = mask_tensor
            all_sameins_list.append(new_neigh)
            all_masks_list.append(new_mask)
        else:
            all_sameins_list.append(neigh_tensor)
            all_masks_list.append(mask_tensor)

    all_sameins = torch.cat(all_sameins_list, dim=0).numpy()
    all_masks   = torch.cat(all_masks_list,   dim=0).numpy()

    flat_metadata = [item for b in buffer for item in b[4]]
    meta_idxs     = np.array([m["idx"]                for m in flat_metadata])
    meta_num_same = np.array([m["num_same_instrument"] for m in flat_metadata], dtype=np.int32)
    meta_survey   = np.array([m["anchor_survey"].encode("utf-8") for m in flat_metadata])

    print(f"Saving {filename} | shape: {all_targets.shape} ...")
    with h5py.File(filename, "w") as f:
        f.create_dataset("targets",        data=all_targets,  compression="lzf")
        f.create_dataset("samegals",       data=all_samegals, compression="lzf")
        f.create_dataset("sameins",        data=all_sameins,  compression="lzf")
        f.create_dataset("neighbor_masks", data=all_masks,    compression="lzf")
        f.create_dataset("meta_idx",                   data=meta_idxs)
        f.create_dataset("meta_num_same_instrument",   data=meta_num_same)
        f.create_dataset("meta_survey",                data=meta_survey)


def build_dataset(mode: str, source: str, max_neighbors: int, norm: str):
    if mode == "neighbors":
        return NeighborsDataset(hdf5_path=source, max_neighbors=max_neighbors)
    from galaxy_counter.data.generic import GenericNeighborsDataset, compute_norm_stats

    stats = compute_norm_stats(source) if norm == "auto" else None
    return GenericNeighborsDataset(source, max_neighbors=max_neighbors, norm=stats)


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Pre-bake neighbour batches into HDF5 shards.")
    ap.add_argument("--source", default=None, help="neighbours HDF5 (default: paths 'neighbors_h5')")
    ap.add_argument("--out-dir", required=True, help="directory for the shard files")
    ap.add_argument("--mode", choices=["neighbors", "generic"], default="neighbors")
    ap.add_argument("--max-neighbors", type=int, default=5, help="neighbour slots per sample (paper: 5)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8, help="more workers = faster random reads")
    ap.add_argument("--chunks-per-file", type=int, default=50, help="batches per shard")
    ap.add_argument("--norm", choices=["auto", "none"], default="auto", help="generic mode: normalization")
    args = ap.parse_args(argv)

    SOURCE_H5 = args.source or str(paths.require("neighbors_h5"))
    OUTPUT_DIR = args.out_dir
    BATCH_SIZE, NUM_WORKERS, CHUNKS_PER_FILE = args.batch_size, args.num_workers, args.chunks_per_file
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    dataset = build_dataset(args.mode, SOURCE_H5, args.max_neighbors, args.norm)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collate_neighbors,
        drop_last=False,
        persistent_workers=NUM_WORKERS > 0,
        pin_memory=False,
    )

    buffer        = []
    shard_counter = 0

    print(f"Starting at {datetime.now().isoformat()}")
    print(f"Output: {OUTPUT_DIR} | total batches: {len(dataloader)}")

    try:
        for batch in tqdm(dataloader):
            buffer.append(batch)
            if len(buffer) >= CHUNKS_PER_FILE:
                save_shard(shard_counter, buffer, OUTPUT_DIR, dataset.max_neighbors)
                buffer = []
                shard_counter += 1

        if buffer:
            save_shard(shard_counter, buffer, OUTPUT_DIR, dataset.max_neighbors)

        total_shards = shard_counter + (1 if buffer else 0)
        print(f"Done at {datetime.now().isoformat()} | wrote {total_shards} shards.")

    except Exception as e:
        if buffer:
            print(f"Error: {e}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            print("Saving buffered batches to recovery shard ...", file=sys.stderr)
            save_shard(shard_counter, buffer, OUTPUT_DIR, dataset.max_neighbors)
            normal_path   = os.path.join(OUTPUT_DIR, f"neighbors_shard_{shard_counter:04d}.h5")
            recovery_path = os.path.join(OUTPUT_DIR, f"neighbors_shard_{shard_counter:04d}_recovery.h5")
            os.rename(normal_path, recovery_path)
            print(f"Recovery shard saved: {recovery_path}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
