# Model architecture

This page describes the model in
[`src/galaxy_counter/models/flow_matching.py`](../src/galaxy_counter/models/flow_matching.py)
for readers who want to understand it or change it. The model class is
`ConditionalFlowMatchingModule`, a PyTorch Lightning module (the old import path
`galaxy_counter.models.double_train_fm_neighbors` still works as an alias).
Unless stated otherwise, shapes use the paper configuration
([`configs/train_paper.yaml`](../configs/train_paper.yaml)): 48x48 stamps, 4 channels,
`cross_attention_dim` 16 and 5 neighbours. For training commands see
[training.md](training.md); for embeddings and probes see [evaluation.md](evaluation.md).
[Notebook 02](../notebooks/02_architecture_tour.ipynb) runs each component below on small
tensors and prints the shapes, the loss and a sampling loop.

## Overview

The model generates an object's image as seen by one instrument (the *target*):

| Part | Attribute | Input | Output |
|---|---|---|---|
| physics encoder | `encoder_1` | the same object seen through the *other* instrument, `(B, C, H, W)` | `S` tokens of width `D` per image |
| instrument encoder | `encoder_2` | up to `k` *other* objects seen through the *same* instrument nearby on the sky, `(B, k, C, H, W)` | `S` tokens per neighbour |
| velocity network | `velocity_model` | noisy image `x_t`, time `t`, all `(1+k)*S` tokens | velocity `(B, C, H, W)` |

`S` is the number of tokens per image (4 at 48 px) and `D` is `cross_attention_dim`
(16 in the paper). A *token* is one vector of the sequence the UNet cross-attends to.

```mermaid
flowchart LR
    SG["same object, other instrument<br/>(B, C, H, W)"] --> E1["encoder_1 (physics)<br/>ResNet-18 + 1x1 conv"]
    NB["k other objects, same instrument<br/>(B, k, C, H, W)"] --> E2["encoder_2 (instrument)<br/>ResNet-18 + 1x1 conv"]
    E1 --> T1["(B, S, D)"]
    E2 --> T2["(B, k, S, D), padded slots zeroed<br/>-> (B, k*S, D)"]
    T1 --> CAT["concatenate<br/>(B, (1+k)*S, D)"]
    T2 --> CAT
    XT["x_t = (1 - t) x0 + t x1"] --> U["UNet2DConditionModel<br/>cross-attention in every block"]
    TS["timesteps = t * 1000"] --> U
    CAT --> U
    U --> V["velocity (B, C, H, W)<br/>MSE against x1 - x0"]
```

After training, the encoders are the product: `encoder_1` gives the physics embedding,
`encoder_2` the instrument embedding (`galaxy_counter.downstream.embed`).

## What each input can provide

Each training example picks one instrument for the target. The datasets use a parity
rule: even dataset index means the first instrument, odd means the second. A
shuffled batch therefore mixes both directions (for example HSC generated from Legacy,
and Legacy generated from HSC).

| Information in the target image | physics view (`encoder_1`) | neighbours (`encoder_2`) |
|---|---|---|
| the object: shape, size, colour, brightness | yes, it is the same object | no, they are different objects |
| the target instrument: PSF (point-spread function, the blur), pixel scale, noise, depth, local observing conditions | no, it was taken by the other instrument | yes, same instrument and same sky region |

**Why the split emerges.** The UNet must predict the velocity that moves noise towards
the target. To lower the loss it needs both kinds of information. Only `encoder_1` can
supply the object's own properties. Only `encoder_2` can supply the target instrument's
conditions. No label tells either encoder what "physics" or "instrument" means; the
split comes only from which images go into which encoder.

**There is no instrument label.** The model learns which instrument to render only from
the neighbour images. Neighbours from HSC make the output look like HSC. This is what
makes re-observation possible: keep the physics view, swap the neighbours for ones from
another instrument or sky region, and sample.

**What can go wrong.**

- *The physics latent can keep the other instrument's conditions.* `encoder_1` sees the
  other instrument's PSF, noise and depth. The loss only makes this information useless
  for the target; nothing removes it. The small token budget (64 numbers per image in
  the paper) adds some pressure, but there is no explicit penalty. The optional
  [geometric loss](#geometric-loss-optional) is one push towards instrument-invariant
  physics embeddings; the paper used weight 0.
- *Some quantities reach both encoders.* Anything tied to sky position is visible in
  both inputs; Galactic extinction, for example, reddens the target and its neighbours.
- *The instrument latent can carry some physics.* Nearby objects are not independent of
  the target (galaxies cluster), and nothing stops `encoder_2` from encoding them.
- *Random neighbours give a weak instrument latent.* `data.random_neighbors: true`
  (generic data mode) replaces sky neighbours with random rows of the same instrument.
  They carry the instrument's identity and average conditions, not the local PSF or
  depth. Use it as an ablation.
- *Untrained encoders already carry information.* Compare against an untrained model of
  the same architecture and [initialisation](#encoder-initialisation-zero_init_last).

**Check with probes.** Train a small regressor from each embedding to physical
properties (size, shape, colour, redshift, mass) and to observing conditions (PSF size,
depth). A disentangled model predicts physics well from `encoder_1` and poorly from
`encoder_2`, and the reverse for conditions. `galaxy_counter.downstream.probe` runs quick
scikit-learn probes on any embeddings; see [evaluation.md](evaluation.md). Note that the
paper's final downstream table came from a later, unified evaluation (a single
5,469-galaxy cross-matched set) in the research code, which is not part of this
repository. The `prepare_embeddings -> train_probes -> plot_r2` pipeline here is the
earlier development pipeline. It does not reproduce the paper table.

## The conditioning encoders

Both encoders are instances of `ResNetEncoder`. They share the architecture but not the
weights (11,187,856 parameters each with 4 input channels and `D = 16`).

1. **Backbone.** `timm.create_model('resnet18', features_only=True, out_indices=(2, 3, 4),
   pretrained=pretrained_encoder, zero_init_last=encoder_zero_init_last)`. This returns
   the layer2, layer3 and layer4 maps. At 48 px they are `(B, 128, 6, 6)`,
   `(B, 256, 3, 3)` and `(B, 512, 2, 2)`. Only the last (layer4) map is used; the other
   two are computed and discarded.
2. **Input channels.** If `cond_channels != 3`, the stem convolution `conv1` is replaced
   by a new `Conv2d(cond_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)`.
   With `pretrained_encoder=True` this layer is therefore not pretrained.
3. **Projection.** `proj = Conv2d(512, cross_attention_dim, kernel_size=1)`.
4. **Tokens.** The `(B, D, h, w)` map is flattened to `(B, h*w, D)`: one token per
   spatial position of the layer4 map.

**Token count.** Five stride-2 stages (stem conv, max-pool, layer2, layer3, layer4)
each map a side of `n` pixels to `ceil(n / 2)`. So `h = ceil(H / 32)`,
`w = ceil(W / 32)` and `S = h * w`.

| Input size | layer4 map | Tokens `S` | Flat embedding (`S * D`, `D = 16`) |
|---|---|---|---|
| 32x32 | 1x1 | 1 | 16 |
| 48x48 (paper) | 2x2 | 4 | 64 |
| 64x64 | 2x2 | 4 | 64 |
| 96x96 | 3x3 | 9 | 144 |
| 160x160 | 5x5 | 25 | 400 |

**BatchNorm.** The encoders use BatchNorm. In training mode, `encoder_2` normalises over
all `B*k` neighbour images, including padded (all-zero) slots; only their output tokens
are zeroed afterwards. In eval mode the running statistics are used. With inputs of 32 px
or less the layer4 map is 1x1, so training mode needs at least 2 images per encoder call
(PyTorch raises "Expected more than 1 value per channel when training").

### Encoder initialisation (zero_init_last)

timm builds ResNets with `zero_init_last=True` by default. This zeroes the scale of the
last BatchNorm in every residual branch, so each residual block initially outputs only
its shortcut. An untrained encoder is then effectively the stem conv plus the strided
1x1 shortcut convolutions, which sample a sparse grid of input pixels. Training has to
grow the residual branches before the encoder sees the whole stamp.

The input pixels each token depends on in an untrained encoder (measured from input
gradients, 4 channels):

| Input | `zero_init_last=True` (paper) | `zero_init_last=False` |
|---|---|---|
| 32x32, 1 token | rows 0-5, columns 0-5 (a corner; 36 of 1,024 pixels) | all pixels |
| 48x48, 4 tokens | rows and columns in {0-5, 27-37}; no token covers the stamp centre | all pixels, every token |

The switch is the constructor argument `encoder_zero_init_last`, which is also a
training-config key (`model.encoder_zero_init_last`). The default, `True`, is the paper
behaviour; `False` starts training with all residual branches active.
`configs/train_paper.yaml` keeps the default; `configs/train_toy.yaml` sets `false`, because its
32 px stamps give a single token. To train the toy model with the paper behaviour instead:

```bash
python -m galaxy_counter.training.train --config configs/train_toy.yaml \
    --set model.encoder_zero_init_last=true --set run.name=toy-zero-init
```

Checkpoints that do not store the argument (the paper checkpoints) load with `True`. The
untrained baselines of the evaluation tools copy the trained model's setting. The
contrastive baseline always uses the timm default.

Measured effect of the switch on training and on the probes:

On the toy survey (32 px stamps, one token per image; 3000 steps, batch 32, lr 1e-4, cosine
schedule, `lambda_geometric` 0; held-out MLP probe R² on the instrument-A view of 1000 objects):

| | `true` (default) | `false` |
|---|---|---|
| untrained physics latent: size / flux / colour | -0.03 / -0.09 / -0.18 | 0.53 / 0.92 / 0.58 |
| trained physics latent: size / flux / axis ratio / colour | 0.75 / 0.98 / 0.77 / 0.99 | 0.76 / 0.97 / 0.80 / 0.98 |
| noise level left in the trained physics latent | 0.37 | 0.10 |
| trained instrument latent: noise level | 0.95 | 0.97 |
| physics pair distance ratio (trained) | 0.32 | 0.26 |

Both settings learn the physics latent about equally well: training grows the residual
branches, so the paper default works. `false` leaves less instrument information in the
physics latent, and it changes the *untrained* baseline completely: with `true` an untrained
32 px encoder sees only a 6x6 corner of the stamp and carries almost nothing, so always build
the untrained twin with the same setting as the trained model. The effect on the HSC x Legacy
model has not been measured; the paper used `true`. (In the same tests, lr 3e-4 diverged with
either setting, and `lambda_geometric` 0.3 made the physics latent lose information.)

## Conditioning sequence and masking

`forward(x_t, t, cond_image_samegal, cond_image_sameins, masks)` builds the
cross-attention sequence. Shapes with the paper configuration (`k = 5`, `S = 4`,
`D = 16`):

| Step | Tensor | Shape |
|---|---|---|
| noisy target | `x_t` | `(B, 4, 48, 48)` |
| time | `t`, passed to the UNet as `t * 1000` | `(B,)` |
| physics view | `cond_image_samegal` | `(B, 4, 48, 48)` |
| neighbours | `cond_image_sameins` | `(B, 5, 4, 48, 48)` |
| neighbour mask (1 = real, 0 = padding) | `masks` | `(B, 5)` |
| physics tokens | `encoder_1(cond_image_samegal)` | `(B, 4, 16)` |
| neighbours as one batch | `cond_image_sameins.flatten(0, 1)` | `(5B, 4, 48, 48)` |
| instrument tokens | `encoder_2(...)`, then `unflatten` | `(5B, 4, 16)` -> `(B, 5, 4, 16)` |
| masked | `* masks.view(B, k, 1, 1)` | `(B, 5, 4, 16)` |
| flattened | `.flatten(1, 2)` | `(B, 20, 16)` |
| conditioning sequence | `cat([physics, instrument], dim=1)` | `(B, 24, 16)` |
| output velocity | `velocity_model(...).sample` | `(B, 4, 48, 48)` |

The number of neighbour slots `k` comes from the batch: fixed when pre-baked shards are
written (`galaxy_counter.data.shards_save --max-neighbors`, default 5), or, with
on-the-fly loading, the largest neighbour count in the batch (`collate_neighbors`).

Properties of this design (checked with diffusers 0.38):

- **The content of padded slots has no effect.** Their tokens are multiplied by 0
  (`tests/test_model.py::test_padded_neighbours_are_ignored`).
- **Zeroing is not an attention mask.** The cross-attention key and value projections
  have no bias, so a zero token has a zero key and a zero value. It still takes a share
  of the softmax (its logit is 0) and contributes nothing. The *number* of padded slots
  can therefore change the output; their content cannot.
- **The sequence is a set.** The conditioning tokens get no positional encoding, so the
  output does not depend on the order of the neighbours or of the tokens. The UNet can
  tell physics tokens from instrument tokens only by their content.

## The velocity network

`velocity_model` is a diffusers `UNet2DConditionModel`:

```python
UNet2DConditionModel(
    sample_size=image_size,
    in_channels=in_channels, out_channels=in_channels,
    layers_per_block=layers_per_block,
    block_out_channels=tuple(model_channels * m for m in channel_mult),
    down_block_types=("CrossAttnDownBlock2D",) * 4,
    up_block_types=("CrossAttnUpBlock2D",) * 4,
    cross_attention_dim=cross_attention_dim,
    attention_head_dim=attention_head_dim,
)
```

- **Levels.** Four down blocks and four up blocks. The first three down blocks halve
  the resolution; the last does not. The paper model runs at 48 -> 24 -> 12 -> 6 pixels
  with 128, 256, 512 and 512 channels. The middle block is the diffusers default
  `UNetMidBlock2DCrossAttn`.
- **Attention everywhere.** Every block, including the full-resolution one, is a
  cross-attention block. Each down block has `layers_per_block` ResNet layers, each
  followed by a transformer block (self-attention, cross-attention to the conditioning
  sequence, feed-forward). Each up block has `layers_per_block + 1` of them.
- **Heads.** Despite its name, diffusers uses `attention_head_dim` as the *number* of
  attention heads when `num_attention_heads` is not given. With the default 8, every
  attention layer has 8 heads, so the head width is 16 at 128 channels and 64 at 512.
- **Time.** `t` in [0, 1] is multiplied by 1000 and passed as `timesteps` to the
  sinusoidal time embedding (the 0-1000 range of diffusion timesteps).
- **Size.** The paper configuration has 183,453,860 parameters: 161,078,148 in the UNet
  and 11,187,856 in each encoder.

## Training objective

`compute_loss(batch)` takes the batch tuple
`(anchor_image, same_galaxy, same_instrument, masks, metadata)`. A 4-tuple without
`masks` is also accepted (all neighbours are then treated as valid). `metadata` is a
list of dicts; each must contain `anchor_survey`, the name of the target's instrument.

### Flow matching

With target `x1` and Gaussian noise `x0`:

```text
t      ~ Uniform(0, 1), one value per example
x_t    = (1 - t) * x0 + t * x1
target = x1 - x0                       (the velocity of the straight path)
loss   = mean over examples of mean over (C, H, W) of (v_theta(x_t, t, cond) - target)^2
```

The loss is computed per example and then averaged. For logging only, it is also
averaged per instrument (keyed by `survey_names`) as `train/loss_generative_<name>` and
`val/loss_generative_<name>`, NaN when a batch has no example of that instrument.

`mask_center=True` restricts the loss to the central `min(48, W)` square. With 48 px
stamps it has no effect; it matters only for larger stamps. `lambda_generative = 0`
skips the flow-matching term.

### Geometric loss (optional)

If `lambda_geometric > 0`, a debiased Sinkhorn divergence (`geomloss.SamplesLoss(loss=
'sinkhorn', p=2, blur=0.01, debias=True, backend='tensorized')`) is added. It compares
two point clouds of flattened `encoder_1` embeddings (`S * D` numbers each):
`encoder_1(x1)` for the targets and `encoder_1(same_galaxy)` for the other-instrument
views of the same objects.

It aligns the *batch distributions* of the two sets, not the pairs: the matching between
points is whatever the optimal transport plan finds. Because anchors alternate between
instruments, each cloud mixes both instruments. The aim is a physics embedding whose
distribution does not depend on the instrument. Gradients flow into `encoder_1` through
both clouds. The total loss is
`lambda_generative * flow_matching + lambda_geometric * sinkhorn`. The paper model used
`lambda_geometric = 0`, which is also the constructor and training-config default. A value
above 0 needs `geomloss` (`pip install -e ".[geometric]"`), also when you only load such a
checkpoint; `load_checkpoint(path, lambda_geometric=0.0)` loads it without
geomloss (the loss has no weights).

## Sampling

`sample(cond_image_samegal, cond_image_sameins, masks=None, num_steps=None,
x_noise=None)` integrates the learned velocity with the Euler method, from Gaussian
noise at `t = 0` to an image at `t = 1`: `x <- x + v_theta(x, i/N, cond) / N` for
`i = 0 .. N-1`. `N` is `num_steps`, or `num_integration_steps` when not given; there is
no other solver. The start is `x_noise` if given (shape
`(B, in_channels, image_size, image_size)`, else a `ValueError`), fresh noise otherwise.
The conditioning sequence does not change during integration, so `sample` builds it once
with `encode_conditioning(samegal, sameins, masks)` and then calls
`velocity(x_t, t, cond_embedding)` at every step (`forward` is these two calls in a row; in
eval mode the result is identical). Pass the same `x_noise` to compare samples under
different conditioning:

```python
import torch
from galaxy_counter.models.flow_matching import load_checkpoint

# physics_view (B, C, H, W); neighbours (B, k, C, H, W); masks (B, k) bool
model = load_checkpoint("model.ckpt", num_integration_steps=50)
noise = torch.randn(len(physics_view), model.in_channels, model.image_size, model.image_size)
as_observed = model.sample(physics_view, neighbours, masks, x_noise=noise)
reobserved = model.sample(physics_view, other_neighbours, other_masks, x_noise=noise)
```

Cost: `forward` runs both encoders on every call, so each Euler step re-encodes the
physics view and all `k` neighbours ([Where to change things](#where-to-change-things)).

## Validation hooks and logging

| Hook | What it does |
|---|---|
| `training_step` | Logs `train/loss`, `train/loss_generative_total`, `train/loss_generative_<name>`, `train/loss_geom_total`. |
| `validation_step` | Logs `val/loss`, `val/loss_generative_total`, `val/loss_generative_<name>`, `val/loss_geom_total`. On the first batch it caches `num_sample_images` examples for the sample grid and `num_mse_images` for the MSE. It collects target images from the first `num_umap_batches` batches for the UMAP. |
| sample grid | Up to 6 rows. Columns: physics view, first neighbour, target, 5 samples, mean of the samples. Two versions: each panel scaled to its own range, and each row scaled to the target's per-channel range. The first 3 channels are shown as RGB; with 1 or 2 channels the last channel is repeated. |
| `val/mse`, `val/mse_32` | Mean squared error between the cached targets and one sample each, over the central `min(48, image_size)` and `min(32, image_size)` squares. At 48 px, `val/mse` covers the whole image. |
| `val/mse_<name>` | The same over the central `min(48, image_size)` square, per instrument. |
| UMAP grid | Encodes the collected targets with both encoders. One UMAP per token position plus one of the flattened tokens; columns `encoder_1` and `encoder_2`; points coloured by instrument. Needs `umap-learn` and examples of both instruments. Errors are printed, not raised. |

Where the figures go. With the Weights & Biases logger (`logger.kind: wandb`) the
grids are logged as `val/sample_grid` and `val/sample_grid_row_scaled`. With other
loggers they are saved as `val_sample_grid[_row_scaled]_step<N>.png` in `figures_dir`,
if set. The UMAP is always saved as `umap_latent_space_step<N>.png` in `figures_dir`
(`./figures` when `None`); with W&B it is also logged as `latent_space/umap_grid`. The
training CLI sets `figures_dir` to `<run directory>/figures`.

Validation is expensive: every sample costs `num_integration_steps` passes through the
whole model. The grid draws 5 samples for each of up to 6 rows; the MSE draws one per
cached example. Lower `num_integration_steps` or `num_mse_images`, or set
`num_umap_batches: 0`, to speed it up. The training CLI keeps the checkpoint with the
lowest `val/loss`, which uses random `t` and noise and is therefore noisy.

## Optimiser and learning-rate schedule

The optimiser is `AdamW(self.parameters(), lr=lr)` with the PyTorch default weight decay
(0.01). `lr_schedule` selects the scheduler:

| `lr_schedule` | Scheduler | Behaviour with step-based training |
|---|---|---|
| `paper` | `CosineAnnealingLR(T_max=trainer.max_epochs)`, stepped per epoch | The published behaviour, including a quirk (below). |
| `cosine` (default) | `CosineAnnealingLR(T_max=trainer.estimated_stepping_batches)`, stepped per step | Cosine decay from `lr` to 0 over `max_steps`. |
| `linear` | `LinearLR(start_factor=1, end_factor=0, total_iters=trainer.estimated_stepping_batches)`, per step | Linear decay from `lr` to 0. |
| `constant` | none | `lr` throughout. |

**The `paper` quirk.** Training is step-based, so Lightning sets `max_epochs = -1` and
the cosine schedule gets `T_max = -1`. The learning rate then does not anneal: it
alternates between `lr` and 0 at every epoch boundary. About half of all optimizer steps
apply no update. The period is the epoch length, so it depends on the dataset size. It
is kept so that the published runs can be reproduced, and
`tests/test_model.py::test_lr_schedules` checks it. It is not the default: both the
constructor and the training CLI default to `cosine`, and so does
[`configs/train_paper.yaml`](../configs/train_paper.yaml). Set `lr_schedule: paper` to
reproduce the published runs exactly. Use `cosine` for new runs.
`cosine` and `linear` raise a `ValueError` if the trainer has neither a finite
`max_steps` nor a finite `max_epochs` (`trainer.estimated_stepping_batches`).

## Constructor arguments

All arguments of `ConditionalFlowMatchingModule.__init__`. "Train CLI" is the default in
`DEFAULTS` of `galaxy_counter.training.train`; "not a key" means the config cannot set it
(only `concat_conditioning`).

| Argument | Default | Train CLI | Meaning |
|---|---|---|---|
| `in_channels` | 4 | 4 | Channels of the target image; UNet input and output channels. |
| `cond_channels` | 4 | 4 | Input channels of both encoders. |
| `image_size` | 64 | 48 | UNet `sample_size`; size of the noise in `sample`. |
| `model_channels` | 128 | 128 | Base UNet width. Multiple of 32. |
| `channel_mult` | `(1, 2, 4, 4)` | `[1, 2, 4, 4]` | Width multiplier per UNet level. Exactly 4 entries. |
| `layers_per_block` | 2 | 2 | ResNet + transformer layers per down block (+1 per up block). |
| `attention_head_dim` | 8 | 8 | Passed to diffusers; acts as the number of attention heads. |
| `cross_attention_dim` | 256 | 16 | Token width `D` of both encoders and of the UNet cross-attention. |
| `pretrained_encoder` | `False` | `False` | ImageNet weights for the ResNet-18s (the stem is re-initialised if `cond_channels != 3`). |
| `encoder_zero_init_last` | `True` | `true` | timm `zero_init_last` for both encoders. `True` = paper; `False` = residual branches active from the start. |
| `concat_conditioning` | `False` | not a key | Must stay `False`; `True` raises `ValueError`. |
| `lr` | 1e-4 | 1e-4 | AdamW learning rate. |
| `num_sample_images` | 8 | 10 | Examples cached from the first validation batch for the sample grid (at most 6 are drawn). |
| `num_mse_images` | 64 | 32 | Examples cached for `val/mse` (capped by the batch size). |
| `num_integration_steps` | 500 | 250 | Default Euler steps in `sample`, used by validation. |
| `lambda_generative` | 1.0 | 1.0 | Weight of the flow-matching loss; 0 skips it. |
| `lambda_geometric` | 0.0 | 0.0 | Weight of the Sinkhorn loss; above 0 needs `geomloss`. |
| `num_umap_batches` | 8 | 8 | Validation batches collected for the UMAP grid; 0 disables it. |
| `mask_center` | `False` | `False` | Compute the loss on the central `min(48, W)` square only. |
| `survey_names` | `("hsc", "legacy")` | `null` (the dataset's names) | The two instrument names, matched against `metadata["anchor_survey"]`. Used for metric names and plot labels only. Must be a pair. |
| `lr_schedule` | `"cosine"` | `"cosine"` | `paper`, `cosine`, `linear` or `constant`; anything else raises `ValueError`. |
| `figures_dir` | `None` | `null` (`<run directory>/figures`) | Where validation figures are saved. |

## Constraints

- **`model_channels` must be a multiple of 32.** The diffusers UNet uses GroupNorm with
  32 groups (`ValueError: num_channels must be divisible by num_groups` otherwise).
- **`channel_mult` must have exactly 4 entries.** The four down and up block types are
  hardcoded in `__init__`.
- **`image_size` must be divisible by 8.** The UNet halves the resolution three times.
  diffusers can force the upsampled sizes for other inputs, but that path is not tested
  here.
- **Same channels and size everywhere.** Both instruments must give images with the
  same channel count and size, and in practice `in_channels == cond_channels`: anchors
  alternate between instruments, so one example's target is another's conditioning
  image. Select or pad bands and resample beforehand ([data_format.md](data_format.md)).
- **`concat_conditioning` is not supported**, and every metadata dict needs
  `anchor_survey` when the flow-matching loss is on.

## Loading checkpoints

`galaxy_counter.models.flow_matching.load_checkpoint(path, map_location="cpu",
strict=True, **overrides)` returns a model in eval mode; `downstream.embed.load_model`,
`downstream.prepare_embeddings` and `retrieval.build_latents` use it. The published
checkpoints were trained with the authors' research code and store extra
hyperparameters for variants this package does not include (`instrument_zdim`,
`pooled_conditioning`, `all_attention`, ...). The loader drops each one when its value
gives this architecture and raises `ValueError` otherwise, so a different variant never
loads silently. `overrides` replace stored hyperparameters (e.g.
`num_integration_steps=50`). Checkpoints are not distributed with this repository; they
are available from the authors on request.

## The contrastive baseline

[`src/galaxy_counter/baselines/contrastive/model.py`](../src/galaxy_counter/baselines/contrastive/model.py)
defines `DualEncoderContrastiveModule`. It reads the same batches
`(targets, samegals, sameins, masks, metadata)` and uses the same choice of inputs, but
no generative model.

- **Encoders.** `encoder_galaxy` and `encoder_instrument`: timm ResNet-18
  (`out_indices=(4,)`, stem replaced for `in_channels != 3`), global average pooling,
  then `Linear(512, embedding_dim)`. One 256-d vector per image by default, not tokens.
- **Projection heads.** `head_galaxy`, `head_instrument`: `Linear -> GELU -> Linear`,
  256 -> 128 -> 64 by default. The losses use the head outputs; the downstream scripts
  use the encoder outputs.
- **Galaxy branch.** Symmetric CLIP-style InfoNCE (softmax cross-entropy over cosine
  similarities, temperature 0.1). The positive of `encoder_galaxy(target_i)` is
  `encoder_galaxy(samegal_i)`, the same object through the other instrument; the other
  objects in the batch are negatives.
- **Instrument branch.** Multi-positive InfoNCE (temperature 0.1). The candidate pool is
  every valid neighbour in the batch. The positives of `encoder_instrument(target_i)`
  are its own neighbours; all others are negatives, including neighbours of other
  anchors from the same instrument. Loss:
  `-log(sum_positives exp(sim/T) / sum_all exp(sim/T))`. Anchors without valid
  neighbours are dropped.
- **Total and optimiser.** `lambda_galaxy * loss_galaxy + lambda_instrument *
  loss_instrument`, with top-1 retrieval accuracies logged. `AdamW(lr, weight_decay)`
  with `CosineAnnealingLR(T_max=trainer.max_epochs)`, the same scheduler as
  `lr_schedule='paper'`, so the same alternation applies.
- **Training.** `python -m galaxy_counter.baselines.contrastive.train` reads the
  pre-baked shards (`precomputed_h5`); settings are constants at the top of the file.

How it differs from the flow-matching model:

| | Flow-matching model | Contrastive baseline |
|---|---|---|
| Training signal | reconstruct the target from both inputs | pull positives together, push negatives apart |
| Physics invariance | implicit: only `encoder_1` sees the object | explicit: target and other view must match pairwise |
| Instrument signal | needed to render the target | target must pick out its own neighbours among others |
| Embedding | `S` tokens of width `D` (flat: `S * D`) | one pooled vector (`embedding_dim`) |
| Generates images | yes | no |
| Neighbours | conditioning tokens for the UNet | positives for the instrument anchor |

## Where to change things

| To change | Edit |
|---|---|
| encoder backbone | `ResNetEncoder` in `flow_matching.py`: the `timm.create_model` name, and the 512 in `proj` (the channel count of the last feature map) |
| number of tokens per image | the input size, or the encoder's output stride (`S` = positions of the last map) |
| number of UNet levels | the `down_block_types` / `up_block_types` tuples in `__init__` (and `channel_mult`) |
| cost of sampling | split `forward` so the conditioning sequence is built once per `sample` call |
| ODE solver | `sample` |
| a new loss term | `compute_loss`; log it in `training_step` and `validation_step` |
| a new learning-rate schedule | `configure_optimizers` and the allowed names checked in `__init__` |
| new constructor arguments from YAML | add the key to `DEFAULTS["model"]` in `training/train.py` |

Run the CPU test suite after a change: `pytest` (a few minutes on 4 cores).
