# Recipe: use a pretrained checkpoint

**Goal.** Load a trained model (the paper's HSC x Legacy checkpoint or one of your own),
extract physics and instrument embeddings, generate images, and re-observe an object under
other observing conditions.

**Inputs needed.**
- A `.ckpt` file. The paper checkpoints are not distributed with this repository; they are
  available from the authors on request. Checkpoints trained with this package load the same way.
- Images prepared exactly as in training. For the paper model: HSC stamps with 5 bands
  (g, r, i, z, y; 0.168 arcsec/pixel; flux zeropoint 27) and Legacy stamps with 4 bands
  (g, r, i, z; 0.262 arcsec/pixel; nanomaggies), centred on the object and at least 48 px wide.
  The neighbours HDF5 (also on request) has 160x160 stamps of both.

## Steps

1. **Load.** `load_checkpoint` returns the model in eval mode. It refuses checkpoints of
   research-code variants this package does not implement, and loads the weights strictly.
   Keyword arguments override stored hyperparameters:
   ```python
   import torch
   from galaxy_counter.models.flow_matching import load_checkpoint
   model = load_checkpoint("base.ckpt", map_location="cpu", num_integration_steps=50)
   print(model.image_size, model.in_channels, model.hparams.cross_attention_dim)  # paper: 48 4 16
   # model = model.to("cuda")   # sampling is much faster on a GPU
   ```
   `galaxy_counter.downstream.embed.load_model(path, **overrides)` is the same loader.
   Checkpoints are pickles (`torch.load(weights_only=False)`): load only files you trust. A
   checkpoint trained with `lambda_geometric > 0` imports geomloss when it loads; pass
   `lambda_geometric=0.0` to load it without (the paper checkpoint has 0).
2. **Prepare inputs (HSC x Legacy).** Use the training preprocessing: crop to 48 px, clamp,
   rescale HSC to the Legacy flux scale, arcsinh compression, Legacy zoom, normalisation with
   `NORM_DICT["hsc"]` / `NORM_DICT["legacy_zoom"]`, and only the first 4 HSC bands:
   ```python
   from galaxy_counter.data.neighbors import preprocess_raw_image
   hsc = torch.stack([preprocess_raw_image(im, "hsc", crop_size=48)[:4] for im in raw_hsc])     # (N, 4, 48, 48)
   leg = torch.stack([preprocess_raw_image(im, "legacy", crop_size=48) for im in raw_legacy])   # (N, 4, 48, 48)
   ```
   The dataset classes do the same: `NeighborsDataset(h5, max_neighbors=5)` gives training
   triplets, `NeighborsSimpleDataset(h5)` gives `(hsc, legacy, metadata)` per cross-matched
   object, and `galaxy_counter.data.paired.HSCLegacyDatasetZoom(path)` reads the preprocessed
   paired file. Do not use `HSCLegacyDataset` (no Legacy zoom, other statistics). For your
   own generic data use `GenericNeighborsDataset(h5, norm=...)` with the training `norm`.
3. **Embed.**
   ```python
   from galaxy_counter.downstream.embed import encode
   phys_hsc, inst_hsc = encode(model, hsc)   # (N, 64) each: 4 tokens x 16, pooling="flat"
   phys_leg, inst_leg = encode(model, leg)   # pooling="mean" gives (N, 16)
   ```
   For many objects use the CLIs: `python -m galaxy_counter.retrieval.build_latents --checkpoint <ckpt>`
   (latents for kNN search), `python -m galaxy_counter.downstream.umap_latents --checkpoint <ckpt>
   --layout hsc_legacy` (latent maps), `python -m galaxy_counter.downstream.prepare_embeddings
   --checkpoint <ckpt> --suffix <name>` (development probes).
4. **Latent maps** (needs `umap-learn`, the `viz` extra). The paper-style figure puts both views
   of each object into one UMAP per latent and reports the pair distance ratio (two views of one
   object vs random pairs; well below 1 = the latent matches objects across surveys):
   ```bash
   python -m galaxy_counter.downstream.umap_latents --checkpoint base.ckpt --layout hsc_legacy \
       --n 4096 --color-by legacy_PSFSIZE_G --out outputs/umap/umap_hsc_legacy.png
   ```
   The same from Python, on the neighbours file (`--data`, or the paths key `neighbors_h5`):
   ```python
   from galaxy_counter.downstream.umap_latents import embed_hsc_legacy, latent_umaps, plot_latent_umaps
   emb, labels, rows = embed_hsc_legacy(model, "neighbours.h5", n=4096, label_keys=["legacy_PSFSIZE_G"])
   umaps = latent_umaps(emb, ("hsc", "legacy"))
   print(umaps["ratios"])                     # {"physics": ..., "instrument": ...}
   fig = plot_latent_umaps(umaps, ["HSC", "Legacy"], color_by=labels["legacy_PSFSIZE_G"],
                           color_label="legacy_PSFSIZE_G")
   ```
   `embed_hsc_legacy` picks `n` random cross-matched objects and applies the training
   preprocessing. For your own generic data, pass the output of `embed_generic_dataset` to
   `latent_umaps` instead ([evaluation.md](../evaluation.md#latent-maps-umap_latents)).
5. **Reconstruct.** Sampling needs the other view of the object and same-instrument neighbours:
   ```python
   from galaxy_counter.data.neighbors import NeighborsDataset
   ds = NeighborsDataset("neighbours.h5", max_neighbors=5)
   target, samegal, sameins, meta = ds[0]     # even position: target and neighbours are HSC, samegal is Legacy
   masks = torch.ones(1, len(sameins), dtype=torch.bool)
   torch.manual_seed(0)
   noise = torch.randn(1, model.in_channels, model.image_size, model.image_size)
   recon = model.sample(samegal[None], sameins[None], masks, x_noise=noise)   # (1, 4, 48, 48)
   ```
   Odd positions give Legacy targets with HSC as `samegal`. `num_steps` defaults to the model's
   `num_integration_steps`; every Euler step runs both encoders and the UNet (about 183M
   parameters), so use a GPU and fewer steps for quick looks.
6. **Re-observe under other conditions.** Keep `samegal`, swap in neighbours of the same
   instrument from elsewhere on the sky, and reuse the noise so only the conditioning changes:
   ```python
   _, _, other_nb, _ = ds[j]                  # j even (HSC neighbours), an object far from ds[0] on the sky
   reobs = model.sample(samegal[None], other_nb[None], torch.ones(1, len(other_nb), dtype=torch.bool), x_noise=noise)
   ```
   Row `ds.indexes_mmu[j]` of the file has the object's `ra`, `dec`; pick `j` far from
   `ds.indexes_mmu[0]`. The output instrument is set by the neighbours, not by a flag.
7. **Back to flux.** Undo the normalisation, then the arcsinh. Both surveys come out on the
   Legacy flux scale (nanomaggies); the clamp is not undone:
   ```python
   from galaxy_counter.data.normalization import NORM_DICT
   from galaxy_counter.data.preprocessing import RangeCompress
   mean, std = NORM_DICT["hsc"]               # NORM_DICT["legacy_zoom"] for Legacy outputs
   flux = RangeCompress().backward(reobs * std + mean)
   ```
   `galaxy_counter.viz.to_rgb` and `show_row` display multi-band stamps.

`notebooks/04_pretrained_hsc_legacy.ipynb` walks through these steps on real stamps;
`notebooks/01_quickstart.ipynb` does the same on the toy survey.

## How to verify

- `load_checkpoint` returns without error and `model.training` is `False`.
- `recon` resembles `target`: the object of `samegal` with HSC sharpness and noise.
- `encode` gives finite arrays of the expected width; the two views of one object are closer
  in the physics latent than views of different objects (`umap_latents` prints this as the
  pair distance ratio, well below 1 for a good physics latent).

## Common failure modes

| Symptom | Cause and fix |
|---|---|
| `ValueError: ... selects a model variant that galaxy-counter does not implement` | a research checkpoint of another architecture; it needs the research code |
| `Missing key(s)` / `Unexpected key(s)` / `size mismatch` in `load_state_dict` | the checkpoint and the stored hyperparameters disagree; do not switch to `strict=False` to hide it |
| `Survey 'hsc' expects 5 channels` | `preprocess_raw_image` needs all 5 HSC bands; drop y afterwards with `[:4]` |
| conv error about input channels | 5-band HSC fed to the model; slice `[:4]` |
| embeddings or samples look meaningless, no error | inputs not preprocessed and normalised as in training (no Legacy zoom, wrong stats, raw flux) |
| padded neighbour slots act as real neighbours | pass `masks` (True = real); `masks=None` counts every slot as real |
| `Expected all tensors to be on the same device` | move the conditioning images and masks to the model's device (`x_noise` is moved for you) |
