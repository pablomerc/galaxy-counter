"""Train the flow-matching model from a YAML config.

Examples::

    # the configuration used for the paper's HSC x Legacy model (4 GPUs)
    python -m galaxy_counter.training.train --config configs/train_paper.yaml

    # the toy survey on a laptop CPU (a few minutes)
    python -m galaxy_counter.training.train --config configs/train_toy.yaml

    # override any key from the command line
    python -m galaxy_counter.training.train --config configs/train_paper.yaml \\
        --set trainer.devices=1 --set trainer.num_steps=5000 --set logger.kind=csv

    # print the resolved config and exit
    python -m galaxy_counter.training.train --config configs/train_toy.yaml --dry-run

Config sections (see ``DEFAULTS`` below for every key and its default):

* ``data``: which dataset class reads which file, batch size, split, workers.
* ``model``: keyword arguments of ``ConditionalFlowMatchingModule``.
* ``trainer``: steps, devices, precision, validation and checkpoint cadence.
* ``logger``: ``wandb``, ``csv`` or ``none``.
* ``run``: run name, seed, output directory.

Unknown keys are an error, so a typo cannot silently fall back to a default.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import inspect
import json
import os
from pathlib import Path

import torch

# AMD MI210 only: hipBLASLt fails on some matrix shapes (HIPBLAS_STATUS_INVALID_VALUE),
# so prefer plain hipBLAS. Also export TORCH_BLAS_PREFER_HIPBLASLT=0 in the job script.
if getattr(torch.version, "hip", None):
    torch.backends.cuda.preferred_blas_library("hipblas")

from galaxy_counter import paths

DEFAULTS: dict = {
    "run": {
        "name": "neighbours-48x48-zdim16",
        "seed": 42,
        # Checkpoints go to <checkpoint_dir>/<name>/<stamp>/; null = paths 'checkpoint_dir'.
        # <stamp> is the start time, or job<SLURM_JOB_ID>.<step> for multi-task srun launches.
        "checkpoint_dir": None,
        # A checkpoint to resume from (weights, optimizer, step count and LR schedule),
        # e.g. .../checkpoints/latest-step=12000.ckpt. The resumed run gets a new run directory.
        "resume_from": None,
    },
    "data": {
        # precomputed   : pre-baked batches (galaxy_counter.data.shards_save / shards_merge)
        # neighbors     : raw HSC x Legacy neighbours HDF5, preprocessing on the fly
        # neighbors_ram : same, with the raw arrays loaded into RAM first
        # generic       : any two instruments, layout of galaxy_counter.data.generic
        "mode": "precomputed",
        # File to read. null = paths 'precomputed_h5' (precomputed) or 'neighbors_h5' (others).
        "path": None,
        "max_neighbors": 5,          # neighbors / neighbors_ram / generic
        "crop_size": 48,             # neighbors / neighbors_ram
        "random_neighbors": False,   # generic: random same-instrument rows instead of sky neighbours
        # generic: per-instrument {name: [mean, std]}; "auto" measures it on 2000 images; null = none.
        "norm": "auto",
        "val_ratio": 0.05,
        "batch_size": 64,
        "num_workers": 0,
    },
    "model": {
        "in_channels": 4,
        "cond_channels": 4,
        "image_size": 48,
        "model_channels": 128,
        "channel_mult": [1, 2, 4, 4],
        "layers_per_block": 2,
        "attention_head_dim": 8,
        "cross_attention_dim": 16,
        "pretrained_encoder": False,
        # timm's default (paper): residual branches start at zero; false = active from step 0.
        "encoder_zero_init_last": True,
        "lr": 1.0e-4,
        "lr_schedule": "cosine",     # "paper" reproduces the published runs exactly (see docs/training.md)
        "num_sample_images": 10,
        "num_mse_images": 32,
        "num_integration_steps": 250,
        "lambda_generative": 1.0,
        "lambda_geometric": 0.0,
        "num_umap_batches": 8,
        "mask_center": False,
        # null = the dataset's names (hsc/legacy, or the generic file's survey_names attr)
        "survey_names": None,
        "figures_dir": None,
    },
    "trainer": {
        "num_steps": 1_500_000,
        # Divide num_steps by the number of devices (the paper script did this).
        "scale_steps_by_devices": True,
        "accelerator": "auto",
        "devices": 4,
        "precision": "bf16-mixed",
        "val_check_interval": 1000,
        "limit_val_batches": 1.0,
        "log_every_n_steps": 10,
        "checkpoint_every_n_steps": 1000,
        "num_sanity_val_steps": 0,
        "gradient_clip_val": None,
        "enable_progress_bar": True,   # false for notebooks and batch logs
    },
    "logger": {
        "kind": "wandb",   # wandb | csv | none
        "project": "galaxy-flow-matching-neighbours",
    },
}


# --------------------------------------------------------------------------- config

def _merge(base: dict, override: dict, where: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        key = f"{where}{k}"
        if k not in out:
            raise KeyError(f"unknown config key '{key}'. Known keys here: {sorted(out)}")
        if isinstance(out[k], dict):
            if not isinstance(v, dict):
                raise TypeError(f"config key '{key}' is a section; got {v!r}")
            out[k] = _merge(out[k], v, key + ".")
        else:
            out[k] = v
    return out


def _set(cfg: dict, dotted: str, raw: str) -> None:
    import yaml

    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            raise KeyError(f"unknown config section '{k}' in --set {dotted}")
        node = node[k]
    if keys[-1] not in node:
        raise KeyError(f"unknown config key '{dotted}'. Known keys: {sorted(node)}")
    node[keys[-1]] = yaml.safe_load(raw)


def load_config(path: str | None, overrides: list[str] | None = None) -> dict:
    """DEFAULTS, then the YAML file, then ``--set key=value`` overrides."""
    import yaml

    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        _set(cfg, k.strip(), v)
    return cfg


# --------------------------------------------------------------------------- data

def build_datasets(data_cfg: dict, seed: int):
    """Return (train_ds, val_ds, collate_fn, survey_names)."""
    from torch.utils.data import random_split

    from galaxy_counter.data.neighbors import collate_neighbors, simple_collate

    mode = data_cfg["mode"]
    if mode == "precomputed":
        from galaxy_counter.data.neighbors import NeighborsPrecomputedDataset

        path = data_cfg["path"] or str(paths.require("precomputed_h5"))
        dataset = NeighborsPrecomputedDataset(path)
        # Survey names as written by shards_save (first seen = instrument of the even anchors).
        seen = tuple(dict.fromkeys(dataset.meta_survey))
        collate, names = simple_collate, (seen if len(seen) == 2 else ("hsc", "legacy"))
    elif mode in ("neighbors", "neighbors_ram"):
        from galaxy_counter.data.neighbors import NeighborsDataset, NeighborsDatasetRawRAM

        path = data_cfg["path"] or str(paths.require("neighbors_h5"))
        cls = NeighborsDataset if mode == "neighbors" else NeighborsDatasetRawRAM
        dataset = cls(path, crop_size=data_cfg["crop_size"], max_neighbors=data_cfg["max_neighbors"])
        collate, names = collate_neighbors, ("hsc", "legacy")
    elif mode == "generic":
        from galaxy_counter.data.generic import GenericNeighborsDataset, compute_norm_stats

        path = data_cfg["path"] or str(paths.require("neighbors_h5"))
        norm = data_cfg["norm"]
        if norm == "auto":
            norm = compute_norm_stats(path)
            print(f"[data] measured normalization: {json.dumps(norm)}")
            data_cfg["norm"] = {k: [float(v[0]), float(v[1])] for k, v in norm.items()}  # recorded in config.yaml
        dataset = GenericNeighborsDataset(
            path,
            max_neighbors=data_cfg["max_neighbors"],
            norm=norm,
            random_neighbors=data_cfg["random_neighbors"],
            seed=seed,
        )
        collate, names = collate_neighbors, dataset.survey_names
    else:
        raise ValueError(f"unknown data.mode {mode!r}")

    n_val = int(len(dataset) * data_cfg["val_ratio"])
    if n_val < 1:
        raise ValueError(f"val_ratio={data_cfg['val_ratio']} leaves no validation samples out of {len(dataset)}")
    # Same split as the original script: random_split on the global RNG seeded by seed_everything.
    train_ds, val_ds = random_split(dataset, [len(dataset) - n_val, n_val])
    print(f"[data] mode={mode} path={path} train={len(train_ds)} val={len(val_ds)}")
    return train_ds, val_ds, collate, tuple(names)


# --------------------------------------------------------------------------- main

def _is_global_rank_zero() -> bool:
    """True in the process that should write files (works before Lightning sets up DDP)."""
    for var in ("RANK", "LOCAL_RANK", "SLURM_PROCID"):
        if var in os.environ:
            return int(os.environ[var]) == 0
    return True


def _run_dir(base: Path) -> tuple[Path, bool]:
    """Run directory shared by every DDP process of one run. Returns (path, set_env_here).

    * ``srun`` with several tasks (one per GPU): every task computes ``job<id>.<step>``.
    * one process (Lightning then launches the other GPU processes itself): a timestamp,
      made unique if needed, passed to the children through GALAXY_COUNTER_RUN_STAMP.
    """
    stamp = os.environ.get("GALAXY_COUNTER_RUN_STAMP")
    if stamp:
        return base / stamp, False
    if int(os.environ.get("SLURM_NTASKS", "1")) > 1 and "SLURM_JOB_ID" in os.environ:
        return base / f"job{os.environ['SLURM_JOB_ID']}.{os.environ.get('SLURM_STEP_ID', '0')}", False
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    candidate, i = stamp, 1
    while (base / candidate).exists():
        candidate, i = f"{stamp}_{i}", i + 1
    os.environ["GALAXY_COUNTER_RUN_STAMP"] = candidate
    return base / candidate, True


def _num_devices(devices, accelerator) -> int:
    if devices in (-1, "-1", "auto"):
        if accelerator in ("auto", "gpu", "cuda") and torch.cuda.is_available():
            return torch.cuda.device_count()
        return 1
    if isinstance(devices, int):
        return devices
    if isinstance(devices, str) and devices.strip().isdigit():
        return int(devices)
    if isinstance(devices, (list, tuple)):
        return len(devices)
    return 1


def build_model(model_cfg: dict, survey_names):
    from galaxy_counter.models.flow_matching import ConditionalFlowMatchingModule

    kwargs = dict(model_cfg)
    kwargs["channel_mult"] = tuple(kwargs["channel_mult"])
    kwargs["survey_names"] = tuple(kwargs["survey_names"] or survey_names)
    accepted = inspect.signature(ConditionalFlowMatchingModule.__init__).parameters
    unknown = set(kwargs) - set(accepted)
    if unknown:
        raise KeyError(f"model keys not accepted by ConditionalFlowMatchingModule: {sorted(unknown)}")
    return ConditionalFlowMatchingModule(**kwargs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML config (see configs/)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config key, e.g. --set trainer.devices=1 (repeatable)")
    ap.add_argument("--dry-run", action="store_true", help="print the resolved config and exit")
    args = ap.parse_args(argv)

    import yaml

    cfg = load_config(args.config, args.set)
    print(yaml.safe_dump(cfg, sort_keys=False))
    if args.dry_run:
        return cfg

    print("[train] loading torch / lightning ...", flush=True)
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader

    run, data_cfg, tcfg, lcfg = cfg["run"], cfg["data"], cfg["trainer"], cfg["logger"]
    pl.seed_everything(run["seed"], workers=True)

    train_ds, val_ds, collate, survey_names = build_datasets(data_cfg, run["seed"])
    nw = data_cfg["num_workers"]
    loader_kw = dict(batch_size=data_cfg["batch_size"], num_workers=nw, collate_fn=collate,
                     persistent_workers=nw > 0, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    run_dir, stamp_set_here = _run_dir(Path(run["checkpoint_dir"] or paths.get("checkpoint_dir")) / run["name"])
    # Everything after the stamp is chosen sits in try/finally, so a failure cannot leak the stamp
    # into a later run in the same process.
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        if cfg["model"]["figures_dir"] is None:
            cfg["model"]["figures_dir"] = str(run_dir / "figures")
        if _is_global_rank_zero():
            with open(run_dir / "config.yaml", "w") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)

        model = build_model(cfg["model"], survey_names)

        kind = lcfg["kind"]
        if kind == "wandb":
            from pytorch_lightning.loggers import WandbLogger

            logger = WandbLogger(project=lcfg["project"], name=run["name"], save_dir=str(run_dir),
                                 log_model=False, config=cfg)
        elif kind == "csv":
            from pytorch_lightning.loggers import CSVLogger

            logger = CSVLogger(str(run_dir), name="logs")
        elif kind == "none":
            logger = False
        else:
            raise ValueError(f"unknown logger.kind {kind!r}")

        callbacks = [
            ModelCheckpoint(dirpath=run_dir / "checkpoints", monitor="val/loss", mode="min", save_top_k=1,
                            filename="best-epoch={epoch:02d}-step={step}", auto_insert_metric_name=False),
            ModelCheckpoint(dirpath=run_dir / "checkpoints", every_n_train_steps=tcfg["checkpoint_every_n_steps"],
                            save_top_k=1, filename="latest-step={step}", auto_insert_metric_name=False),
        ]

        devices = tcfg["devices"]
        n_dev = _num_devices(devices, tcfg["accelerator"])
        max_steps = int(tcfg["num_steps"] / n_dev) if tcfg["scale_steps_by_devices"] else int(tcfg["num_steps"])
        trainer = pl.Trainer(
            max_steps=max(1, max_steps),
            logger=logger,
            accelerator=tcfg["accelerator"],
            devices=devices,
            strategy="ddp_find_unused_parameters_true" if n_dev > 1 else "auto",
            precision=tcfg["precision"],
            val_check_interval=tcfg["val_check_interval"],
            check_val_every_n_epoch=None,
            limit_val_batches=tcfg["limit_val_batches"],
            log_every_n_steps=tcfg["log_every_n_steps"],
            num_sanity_val_steps=tcfg["num_sanity_val_steps"],
            gradient_clip_val=tcfg["gradient_clip_val"],
            enable_progress_bar=tcfg["enable_progress_bar"],
            callbacks=callbacks,
            default_root_dir=str(run_dir),
        )
        print(f"[train] run directory: {run_dir}")
        trainer.fit(model, train_loader, val_loader, ckpt_path=run["resume_from"])
    finally:
        if stamp_set_here:
            os.environ.pop("GALAXY_COUNTER_RUN_STAMP", None)
    return trainer


if __name__ == "__main__":
    main()
