# Recipe: change the image size or the bands

**Goal.** Train at a stamp size other than 48x48, or with a channel count other than 4, and
know what changes inside the model: token count, sequence length, cost and normalisation.

**Inputs needed.** Data at the new size and channel count, both instruments identical in
`C` and `H`. For the generic layout that means a new HDF5 file; for HSC x Legacy see below.

## What depends on H and C

Each encoder is a ResNet-18 whose layer4 map is `ceil(H/32) x ceil(H/32)`; every map position
becomes one token of width `D = cross_attention_dim`. With `k` neighbours the cross-attention
sequence has `(1+k) * S` tokens.

| `image_size` H | layer4 map | tokens per image S | sequence, k = 5 | flat embedding, D = 16 |
|---|---|---|---|---|
| 32 | 1x1 | 1 | 6 | 16 |
| 40, 48, 64 | 2x2 | 4 | 24 | 64 |
| 96 | 3x3 | 9 | 54 | 144 |
| 128 | 4x4 | 16 | 96 | 256 |

Hard constraints: `H` divisible by 8; the same `C` and `H` for both instruments;
`in_channels = cond_channels = C`; `model_channels` a multiple of 32; `channel_mult` with exactly
4 entries. Any `C >= 1` works: the validation sample grids show the first 3 channels as RGB,
and with 1 or 2 channels they repeat the last channel for display.

Other size-dependent behaviour: `val/mse` and `val/mse_32` use the central `min(48, H)` and
`min(32, H)` squares; `model.mask_center: true` restricts the loss to the central 48x48 (useful
only when `H > 48`). At `H <= 32` the single-token map makes BatchNorm need at least 2 images
per encoder call, so keep `batch_size >= 2`. The UNet cost grows with `H^2`, `encoder_2` runs on
`batch_size x k` images, and the `precomputed` mode needs `(2 + k) x C x H x H x 4` bytes of
RAM per sample in every GPU process.

## Steps: generic layout

1. Write the file at the new size or bands ([new_instrument_pair.md](new_instrument_pair.md),
   steps 1 to 5). If one instrument lacks a band, drop it from both or zero-pad it in the
   instrument that lacks it.
2. In your config set `model.in_channels`, `model.cond_channels` to `C` and `model.image_size`
   to `H`. Keep `cross_attention_dim` small (paper: 16) if you want compact latents; the flat
   embedding has `S * D` numbers.
3. Normalisation: `data.norm: auto` re-measures one `(mean, std)` per instrument on the new
   file. It is one scalar pair per instrument, not per channel; if channels differ strongly in
   scale, standardise each channel when you write the file.
4. Check the model builds and samples at the new shape (CPU, seconds):
   ```python
   import torch
   from galaxy_counter.models.flow_matching import ConditionalFlowMatchingModule
   C, H = 5, 64
   m = ConditionalFlowMatchingModule(in_channels=C, cond_channels=C, image_size=H, model_channels=32,
                                     channel_mult=(1, 2, 2, 2), layers_per_block=1,
                                     cross_attention_dim=16, lambda_geometric=0.0).eval()
   print(m.encoder_1(torch.randn(2, C, H, H)).shape)                       # (2, S, 16)
   print(m.sample(torch.randn(2, C, H, H), torch.randn(2, 5, C, H, H), num_steps=2).shape)
   ```
5. Run the verification commands of [AGENTS.md](../../AGENTS.md#verify-after-every-change)
   with your config, including the smoke train with `--set trainer.num_sanity_val_steps=1`
   (it runs validation before training, so validation-only shape errors show up at once).

## Steps: HSC x Legacy at another crop size

- `data.crop_size` (modes `neighbors` and `neighbors_ram`) sets the crop of the 160x160 raw
  stamps; set `model.image_size` to the same value.
- `preprocess_raw_image` always normalises with `NORM_DICT["hsc"]` and `NORM_DICT["legacy_zoom"]`,
  the 48 px statistics. For another size, measure the statistics on preprocessed crops and pass
  them as `norm_dict={"hsc": [mean, std], "legacy_zoom": [mean, std]}` to the dataset. The
  training CLI does not expose `norm_dict`, so this is a small change in `build_datasets`
  (`training/train.py`). `NORM_DICT` already has `hsc96` and `legacy96_zoom` for 96 px.
  Do not overwrite the 48 px entries: the paper checkpoints depend on them.
- `shards_save` builds `NeighborsDataset` without a crop size, so its shards are always 48 px.
- Bands: `preprocess_image_v2` expects 5 HSC and 4 Legacy channels, and the datasets keep the
  first 4 (g, r, i, z). For another band set, export the preprocessed stamps to the generic layout.
- The paper checkpoints only work at 48x48 with 4 bands.

## How to verify

- The snippet in step 4 prints `(2, S, 16)` with the `S` of the table and `(2, C, H, H)`.
- The smoke train passes its sanity validation and writes a checkpoint.
- With generic data, the training log's `[data] measured normalization` values give normalised
  images with mean near 0 and standard deviation near 1.

## Common failure modes

| Symptom | Cause and fix |
|---|---|
| `num_channels must be divisible by num_groups` | `model_channels` not a multiple of 32 |
| error about `block_out_channels` and `down_block_types` | `channel_mult` does not have 4 entries |
| shape error at the first validation | `image_size` differs from the data |
| `Expected more than 1 value per channel when training` | `H <= 32` and a batch of 1 |
| loss fine but probes poor after a size change | stale normalisation (48 px `NORM_DICT` at another crop), or too few tokens at 32 px |
| `size mismatch` in `load_state_dict` | a checkpoint trained with another `C` or `cross_attention_dim` |
