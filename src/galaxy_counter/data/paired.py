"""Paired HSC/Legacy datasets read from a preprocessed 48x48 HDF5.

These datasets read the *preprocessed* paired file (``hsc_images`` and
``legacy_images`` already cropped, clamped and range-compressed) and only apply
normalization (and the Legacy zoom). They are used by the downstream
evaluation (``galaxy_counter.downstream.prepare_embeddings``), not by training.

Expected HDF5 layout::

    attrs: num_images, crop_size, num_channels
    hsc_images     (N, 4, 48, 48) float32
    legacy_images  (N, 4, 48, 48) float32
"""

import time
from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset

from galaxy_counter.data.normalization import NORM_DICT
from galaxy_counter.data.transforms import zoom_legacy_image


class HSCLegacyDataset(Dataset):
    def __init__(
        self,
        hdf5_path: str,
        norm_dict: dict = NORM_DICT,
        idx_list: list = None,
    ):
        hdf5_path = Path(hdf5_path)
        if not hdf5_path.exists():
            raise FileNotFoundError(f"HDF5 file not found: {hdf5_path}")
        self.hdf5_path = hdf5_path
        self.norm_dict = norm_dict
        self.idx_list = idx_list
        self.num_images = len(idx_list) if idx_list is not None else None

        with h5py.File(hdf5_path, 'r') as f:
            total_images = f.attrs['num_images']
            self.crop_size = f.attrs['crop_size']
            self.num_channels = f.attrs['num_channels']
            if self.idx_list is not None:
                self.hsc_images = torch.from_numpy(f['hsc_images'][self.idx_list]).float()
                self.legacy_images = torch.from_numpy(f['legacy_images'][self.idx_list]).float()
            else:
                self.hsc_images = torch.from_numpy(f['hsc_images'][:total_images]).float()
                self.legacy_images = torch.from_numpy(f['legacy_images'][:total_images]).float()
        if self.idx_list is None:
            self.num_images = total_images
        print(f"Loaded {self.num_images} images into memory, "
        f"shape: ({self.num_images}, {self.num_channels}, {self.crop_size}, {self.crop_size})")
        print(f"Memory usage: ~{2 * self.hsc_images.numel() * 4 / (1024**3):.3f} GB")

    def __len__(self):

        return self.num_images

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.num_images:
            raise IndexError(f"Index {idx} out of range [0, {self.num_images})")
        hsc_image = self.hsc_images[idx]
        legacy_image = self.legacy_images[idx]
        mean_hsc, std_hsc = self.norm_dict['hsc']
        hsc_image = (hsc_image - mean_hsc) / std_hsc
        mean_legacy, std_legacy = self.norm_dict['legacy']
        legacy_image = (legacy_image - mean_legacy) / std_legacy
        return hsc_image, legacy_image

class HSCLegacyDatasetZoom(Dataset):
    def __init__(
        self,
        hdf5_path: str,
        norm_dict: dict = NORM_DICT,
        idx_list: list = None,
        is96: bool = False,
    ):
        hdf5_path = Path(hdf5_path)
        if not hdf5_path.exists():
            raise FileNotFoundError(f"HDF5 file not found: {hdf5_path}")
        self.hdf5_path = hdf5_path
        self.norm_dict = norm_dict
        self.idx_list = idx_list
        self.num_images = len(idx_list) if idx_list is not None else None
        self.is96 = is96

        with h5py.File(hdf5_path, 'r') as f:
            total_images = f.attrs['num_images']
            self.crop_size = f.attrs['crop_size']
            self.num_channels = f.attrs['num_channels']
            if self.idx_list is not None:
                self.hsc_images = torch.from_numpy(f['hsc_images'][self.idx_list]).float()
                self.legacy_images = torch.from_numpy(f['legacy_images'][self.idx_list]).float()
            else:
                self.hsc_images = torch.from_numpy(f['hsc_images'][:total_images]).float()
                self.legacy_images = torch.from_numpy(f['legacy_images'][:total_images]).float()
        if self.idx_list is None:
            self.num_images = total_images
        print(f"Loaded {self.num_images} images into memory, "
        f"shape: ({self.num_images}, {self.num_channels}, {self.crop_size}, {self.crop_size})")
        print(f"Memory usage: ~{2 * self.hsc_images.numel() * 4 / (1024**3):.3f} GB")

    def __len__(self):

        return self.num_images

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.num_images:
            raise IndexError(f"Index {idx} out of range [0, {self.num_images})")
        hsc_image = self.hsc_images[idx]
        legacy_image = self.legacy_images[idx]

        if self.is96:
            mean_hsc, std_hsc = self.norm_dict['hsc96']
        else:
            mean_hsc, std_hsc = self.norm_dict['hsc']
        hsc_image = (hsc_image - mean_hsc) / std_hsc

        # Zoom legacy image and normalize with legacy_zoom stats
        legacy_image = zoom_legacy_image(legacy_image)
        if self.is96:
            mean_legacy_zoom, std_legacy_zoom = self.norm_dict['legacy96_zoom']
        else:
            mean_legacy_zoom, std_legacy_zoom = self.norm_dict['legacy_zoom']
        legacy_image = (legacy_image - mean_legacy_zoom) / std_legacy_zoom
        return hsc_image, legacy_image


def calculate_legacy_stats_before_after_zoom(
    hdf5_path: str,
    zoom_factor: float = 0.64,
    batch_size: int = 1000,
):
    """
    Load all legacy images from a 48x48 dataset, calculate mean/std before zoom,
    apply zoom, then calculate mean/std after zoom, and print both.

    Args:
        hdf5_path: Path to HDF5 file containing the dataset
        zoom_factor: Factor to use for zoom_legacy_image (default: 0.64)
        batch_size: Batch size for processing images (default: 1000)
    """
    hdf5_path = Path(hdf5_path)
    if not hdf5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {hdf5_path}")

    start_time = time.time()
    print(f"Loading legacy images from {hdf5_path}")

    # Load all legacy images
    load_start = time.time()
    with h5py.File(hdf5_path, 'r') as f:
        total_images = f.attrs['num_images']
        crop_size = f.attrs['crop_size']
        num_channels = f.attrs['num_channels']

        print(f"Dataset info: {total_images} images, {crop_size}x{crop_size}, {num_channels} channels")

        # Load all legacy images
        legacy_images = torch.from_numpy(f['legacy_images'][:total_images]).float()

    load_time = time.time() - load_start
    print(f"Loaded {total_images} legacy images in {load_time:.2f} seconds")
    print(f"Image shape: {legacy_images.shape}")

    # Calculate mean and std BEFORE zoom
    stats_start = time.time()
    mean_before = legacy_images.mean().item()
    std_before = legacy_images.std().item()
    stats_time = time.time() - stats_start

    print(f"\n=== BEFORE ZOOM ===")
    print(f"Mean: {mean_before:.6f}")
    print(f"Std:  {std_before:.6f}")
    print(f"(Calculated in {stats_time:.2f} seconds)")

    # Apply zoom to all images in batches
    print(f"\nApplying zoom with factor {zoom_factor}...")
    zoomed_images = []

    num_batches = (total_images + batch_size - 1) // batch_size
    zoom_start = time.time()
    batch_times = []

    for batch_idx, i in enumerate(range(0, total_images, batch_size), 1):
        batch_start = time.time()
        end_idx = min(i + batch_size, total_images)
        batch = legacy_images[i:end_idx]

        # Apply zoom (batch is already 4D: (N, C, H, W))
        batch_zoomed = zoom_legacy_image(batch, factor=zoom_factor)
        zoomed_images.append(batch_zoomed)

        batch_time = time.time() - batch_start
        batch_times.append(batch_time)

        # Calculate progress and time estimates
        elapsed = time.time() - zoom_start
        avg_time_per_batch = elapsed / batch_idx
        remaining_batches = num_batches - batch_idx
        estimated_remaining = avg_time_per_batch * remaining_batches

        progress_pct = (end_idx / total_images) * 100

        print(f"Batch {batch_idx}/{num_batches} ({progress_pct:.1f}%): "
              f"Processed {end_idx}/{total_images} images | "
              f"Elapsed: {elapsed:.1f}s | "
              f"ETA: {estimated_remaining:.1f}s | "
              f"Speed: {batch_size/batch_time:.1f} img/s")

    # Concatenate all zoomed images
    concat_start = time.time()
    legacy_images_zoomed = torch.cat(zoomed_images, dim=0)
    concat_time = time.time() - concat_start
    zoom_total_time = time.time() - zoom_start
    print(f"Zoomed images shape: {legacy_images_zoomed.shape}")
    print(f"Zoom processing completed in {zoom_total_time:.2f} seconds (concat: {concat_time:.2f}s)")

    # Calculate mean and std AFTER zoom
    stats_start = time.time()
    mean_after = legacy_images_zoomed.mean().item()
    std_after = legacy_images_zoomed.std().item()
    stats_time = time.time() - stats_start

    print(f"\n=== AFTER ZOOM ===")
    print(f"Mean: {mean_after:.6f}")
    print(f"Std:  {std_after:.6f}")
    print(f"(Calculated in {stats_time:.2f} seconds)")

    total_time = time.time() - start_time

    print(f"\n=== SUMMARY ===")
    print(f"Before zoom - Mean: {mean_before:.6f}, Std: {std_before:.6f}")
    print(f"After zoom  - Mean: {mean_after:.6f}, Std: {std_after:.6f}")
    print(f"Mean change: {mean_after - mean_before:.6f}")
    print(f"Std change:  {std_after - std_before:.6f}")
    print(f"\n=== TIMING ===")
    print(f"Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print(f"  - Loading: {load_time:.2f}s")
    print(f"  - Zoom processing: {zoom_total_time:.2f}s")
    print(f"  - Stats calculation: {stats_time:.2f}s")

    return {
        'mean_before': mean_before,
        'std_before': std_before,
        'mean_after': mean_after,
        'std_after': std_after,
    }


