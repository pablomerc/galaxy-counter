# experiments/

Research scripts from the authors' original code, kept for reference. They show how
development figures and the AION-1 comparisons were made. They are not part of the
`galaxy_counter` package, and the supported workflow does not need them. For that, see the
[top-level README](../README.md) and [docs/](../docs/codebase_tour.md).

> **Read this before running anything here.**
> - **Not maintained and not tested.** `tests/` does not cover this folder.
> - **Old import paths.** Most scripts add the research-code root to `sys.path` and use flat
>   imports such as `from data import ...`, `from double_train_fm import ...`,
>   `from double_train_fm_neighbors import ...` and `from neighbors import ...`. They fail
>   with `ModuleNotFoundError` until you edit them (see [Reviving a script](#reviving-a-script)).
> - **Model code not in this repo.** Some scripts load earlier model variants:
>   `double_train_fm.py` (a double-encoder model that conditions on a single
>   same-instrument image instead of k neighbours), `train_fm.py` (one conditioning image
>   only) and `double_train_fm_no-attn.py` (a class-conditional variant without
>   cross-attention). These files are not in this repository.
> - **Hard-coded paths.** Data files and run-specific checkpoints point to the authors'
>   cluster storage. None of these files ship with the repo.
> - **AION-1 dependency.** The scripts that encode images with AION-1 need the `aion`
>   package and the `polymathic-ai/aion-base` weights from HuggingFace. `aion` is not a
>   dependency of this repo.
> - **Development evaluation sets.** The AION-1 comparisons use the development sets
>   (the 8,192-galaxy "MMU" subset, PROVABGS x Legacy, PROVABGS x HSC, 4,096 neighbours-file
>   objects). They are not the paper's final unified evaluation on 5,469 cross-matched
>   galaxies, which is not part of this repo. See [docs/evaluation.md](../docs/evaluation.md).

Status labels used below: **reference** = the last version used, worth reading;
**superseded** = replaced by another file listed here; **scratch** = exploration or debugging;
**data** = saved outputs, not code.

## legacy_datasets.py

The triplet, lens and mask datasets of the earlier single-neighbour model. They used to live
in the research `data.py`. This is the only file here that imports from `galaxy_counter`
(`data.normalization.NORM_DICT`, `data.transforms`). It imports without errors, but it is
untested. Contents: `HSCLegacyTripletDataset`, `HSCLegacyTripletDatasetZoom`,
`HSCLegacyTripletDatasetZoomLenses`, `HSCLegacyTripletDatasetMask`,
`BalancedAnchorBatchSampler` (50/50 HSC/Legacy anchors per batch) and `custom_collate_fn`.
They read the preprocessed paired 48x48 HDF5 described in `galaxy_counter.data.paired`.

## aion_benchmark/

Encodes the raw HSC and Legacy stamps with AION-1, averages the tokens into one embedding
per object, and trains MLP probes (hidden sizes 512-256-128, PyTorch Lightning) on the same
targets as our development downstream pipeline. The `predict_*` scripts and the
`aion_vs_ours*` plots do not import `aion`.

| File | What it does | Status |
|---|---|---|
| `aion_model.py`, `aion_model_2.py` | First AION-1 trials on 8 stamps: tokenize and embed, then predict redshift and decode HSC images from Legacy (`aion_model.py`) or only decode HSC images from Legacy (`aion_model_2.py`). Both patch an AION bug (`RescaleToLegacySurvey._reverse_zeropoint`) | scratch |
| `aion_model.ipynb`, `playground.ipynb`, `playground.py` | Look-ups in the neighbours file; `playground.py` is `extract_latents_aion.py` set to 2 examples on CPU, with the output write commented out | scratch |
| `extract_latents_aion.py` | AION-1 embeddings (HSC+Legacy, Legacy only, HSC only) and instrument metadata for 4,096 neighbours-file objects; uses `NeighborsSimpleDataset` | reference |
| `predict_aion.py` | MLP probes on those embeddings (Legacy+HSC mean and Legacy-only mean) | reference |
| `extract_latents_aion_mmu.py`, `predict_aion_mmu.py` | Same for the MMU subset. Aligned rows by index, not by object ID | superseded by `aion_mmu/` |
| `aion_mmu/aion_mmu_match_and_extract.py` | Matches MMU metadata to the neighbours file by HSC object ID, then embeds | reference |
| `aion_mmu/predict_aion_mmu_v2.py` | MLP probes on the matched MMU embeddings (`SHAPE_*`, `EBV`, `a_*`) | reference |
| `extract_latents_aion_legacyprovabgs.py`, `predict_aion_legacyprovabgs.py` | Same for PROVABGS x Legacy; selects rows by preprocessed-file index, not by object ID | superseded by `aion_legacy/` |
| `aion_legacy/aion_legacy_match.py` | Picks cross-matched neighbours-file rows (`source_type` 0) whose `object_id_legacy` is a `TARGETID` in `leagcy_train_overlap_df.csv` (shipped in `data/metadata/`). As committed it keeps the first 512 IDs and writes `extracted_matches_small.h5`, while the next step reads `extracted_matches.h5` | reference (edit before use) |
| `aion_legacy/prepare_aion_legacy.py` | Embeds the matched stamps and joins PROVABGS labels on `legacy_object_id` | reference |
| `aion_legacy/predict_aion_legacy_v2.py` | MLP probes on PROVABGS targets | reference |
| `aion_legacy/scratch.ipynb` | ID matching between the MMU metadata and the neighbours file (16k lines, mostly stored output) | scratch |
| `extract_latents_aion_hscprovabgs.py`, `predict_aion_hscprovabgs.py` | Same for PROVABGS x HSC. Our main `downstream.prepare_embeddings` has no `hsc_provabgs` set | reference |
| `aion_vs_ours.py` | Grouped R^2 bar plots: AION-1 vs our physics and instrument latents vs an untrained encoder | superseded by `aion_vs_ours_all.py` |
| `aion_vs_ours_all.py` | Merges the R^2 CSVs of `predict_aion.py`, `aion_legacy/predict_aion_legacy_v2.py`, `aion_mmu/predict_aion_mmu_v2.py` and our probes into one bar plot and CSV (`--baseline` adds the pixel baseline) | reference |

## visualization/

Plotting scripts from model development. The "Model" column says which model code a script
needs: **neighbours** = the model in this package; **triplet**, **no-attn**, **channel** =
`double_train_fm.py`, `double_train_fm_no-attn.py`, `train_fm.py` (not in this repo).

| File | What it does | Model | Status |
|---|---|---|---|
| `for_paper/reconstruction_pretrained_neighbor.py` | Reconstruction grid (other-instrument view, first neighbour, target, samples, mean) on validation batches; saves an HDF5 for replotting | neighbours | reference |
| `for_paper/replot_reconstruction.py` | Replots chosen examples from that HDF5 without the model | none | reference |
| `for_paper/README_reconstruction.md` | Original usage notes for the two scripts above (research-code paths) | - | reference |
| `generation_study_neighbors.py` | Per target: one sample per single neighbour plus one with all 5, fixed noise | neighbours | reference |
| `re_encoding_neighbors.py` | Generates with own vs swapped neighbours, re-encodes the outputs with both encoders, UMAP | neighbours | reference |
| `load_pretrained_model_neighbors.py` | Latent distances, PCA, t-SNE, UMAP of both encoders, reconstructions, latent cross-prediction | neighbours | reference |
| `load_pretrained_model_neighbors_v2.py` | UMAP/PCA/t-SNE on the first 2,048 training pairs (target vs same object, other instrument) | neighbours | reference |
| `load_pretrained_model_neighbors_v3.py` | Instrument-latent distance: sky neighbours vs random same-survey objects | neighbours or triplet | reference |
| `plot_umap_from_file.py` | Restyles UMAP plots from saved `.npz` + `_metadata.json` | none | reference |
| `neighbors_visualization/latent_space/*.json` | Metadata of four saved UMAP runs; the matching `.npz` arrays are not included | - | data |
| `load_pretrained_model.py` | Triplet-model version of `load_pretrained_model_neighbors.py` | triplet | superseded |
| `load_pretrained_multi_umap.py` | One UMAP per token position (4 tokens of width `z_dim`) | triplet | scratch |
| `umap_visualization.py` | Minimal UMAP of the two encoders | triplet | scratch |
| `umap_ebv_visualization.py` | UMAP grids coloured by catalogue columns (`EBV`, `FLUX_*`, `SHAPE_*`, `a_*`, HSC cmodel magnitudes and PSF shapes, ...) for 8,192 objects | triplet or no-attn | reference |
| `latent_cross_prediction.py` | MLPs that predict Legacy latents from HSC latents, per encoder | triplet | reference |
| `intermediate_visualization.py` | Plots intermediate ResNet feature maps of both encoders | triplet | scratch |
| `load_pretrained_no_attn.py`, `re_encoding.py` | UMAP/PCA/t-SNE and re-encoding study for the class-conditional variant | no-attn | superseded |
| `load_lenses.py`, `load_lenses_v2.py` | Reconstructions of known strong lenses, read from a lens cross-match file, not shipped (`load_lenses.py`), or from 19 hard-coded rows of the paired 48x48 file (`load_lenses_v2.py`) | triplet | scratch |
| `load_lenses_v3.py` | Same with the single-conditioning model | channel | scratch |
| `laod_pretrained_model.ipynb` | Reconstruction-MSE checks (file name typo is original) | channel | scratch |
| `plot_galaxies.ipynb` | Plots stamps from the HuggingFace `legacysurvey_hsc_crossmatched` parquet files | none | scratch |

## Reviving a script

1. Install the package (`pip install -e .`). For `legacy_datasets`, add `experiments/` to
   `PYTHONPATH`. Remove the script's `sys.path.insert(...)` lines.
2. Replace the old imports:

| Old import | New import |
|---|---|
| `from neighbors import ...` | `from galaxy_counter.data.neighbors import ...` (`NeighborsPrecomputedDataset`, `simple_collate`, `NeighborsSimpleDataset`) |
| `from data import HSCLegacyDataset, HSCLegacyDatasetZoom` | `from galaxy_counter.data.paired import ...` |
| `from data import zoom_legacy_image` (also `center_crop`, `center_mask`) | `from galaxy_counter.data.transforms import ...` |
| `from data import HSCLegacyTriplet*, custom_collate_fn, BalancedAnchorBatchSampler` | `from legacy_datasets import ...` (this folder) |
| `NORM_DICT` from `data` | `from galaxy_counter.data.normalization import NORM_DICT` |
| `from image_preprocessing import preprocess_image_v2` (any prefix) | `from galaxy_counter.data.preprocessing import preprocess_image_v2` |
| `from double_train_fm_neighbors import ConditionalFlowMatchingModule` | `from galaxy_counter.models.flow_matching import ConditionalFlowMatchingModule` (`galaxy_counter.models.double_train_fm_neighbors` still works as an alias; the flat `double_train_fm_neighbors` does not) |
| `from double_train_fm import ...`, `from train_fm import ...`, `double_train_fm_no-attn.py` | no equivalent; needs the research code |

3. Load checkpoints with `galaxy_counter.models.flow_matching.load_checkpoint(path)`, not
   `ConditionalFlowMatchingModule.load_from_checkpoint(path)`. It drops the extra
   hyperparameters that research checkpoints store, and raises if a checkpoint is a variant
   this package does not implement.
4. Replace hard-coded paths with `galaxy_counter.paths.get("<key>")`: `neighbors_h5` (raw
   neighbours file), `precomputed_h5` (shards or `.vds`), `mmu_images_h5` and
   `mmu_metadata_h5` (paired 48x48 file and its catalogue), `provabgs_train_fits`,
   `provabgs_eval_fits`, `hsc_provabgs_train_fits`, `metadata_dir`. Run
   `python -m galaxy_counter.paths` to check them.
5. Compare dataset constructor arguments and batch formats with the current classes; they
   may have changed since the scripts were written.
