"""One place to configure where data and outputs live.

Every script that needs a file looks it up here by *key* (``neighbors_h5``,
``precomputed_h5``, ...). For each key the first match wins:

1. the environment variable ``GALAXY_COUNTER_<KEY>`` (upper case), e.g.
   ``GALAXY_COUNTER_NEIGHBORS_H5=/data/neighbours_v2.h5``;
2. the key in a YAML file: ``$GALAXY_COUNTER_PATHS`` if set, otherwise
   ``configs/paths.yaml`` in the current directory, otherwise
   ``configs/paths.yaml`` in the repository checkout;
3. the built-in default (only some keys have one).

Copy ``configs/paths.example.yaml`` to ``configs/paths.yaml`` and edit it.
Command-line flags such as ``--neighbors-h5`` still override all of this.

Run ``python -m galaxy_counter.paths`` to print what each key resolves to.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

# Repository root when running from a source checkout (src/galaxy_counter/paths.py).
REPO_ROOT = Path(__file__).resolve().parents[2]

#: key -> (description, default or None)
KEYS: dict[str, tuple[str, str | None]] = {
    "neighbors_h5": (
        "Raw neighbours HDF5: images_hsc, images_legacy, neighbor_idx_*, source_type, catalogue columns",
        None,
    ),
    "precomputed_h5": (
        "Pre-baked training batches (a shard .h5 or the train .vds from galaxy_counter.data.shards_merge)",
        None,
    ),
    "mmu_images_h5": (
        "Preprocessed paired 48x48 HDF5 (hsc_images, legacy_images) used by downstream evaluation",
        None,
    ),
    "mmu_metadata_h5": (
        "Catalogue columns matching mmu_images_h5 rows (EBV, SHAPE_*, a_*, ...)",
        None,
    ),
    "provabgs_train_fits": ("PROVABGS x Legacy Survey training catalogue (FITS)", None),
    "provabgs_eval_fits": ("PROVABGS x Legacy Survey evaluation catalogue (FITS)", None),
    "hsc_provabgs_train_fits": ("PROVABGS x HSC training catalogue (FITS)", None),
    "metadata_dir": (
        "Directory with the *_overlap_df.csv row maps shipped in data/metadata",
        str(REPO_ROOT / "data" / "metadata"),
    ),
    "checkpoint_dir": ("Where training writes checkpoints", "./outputs/checkpoints"),
    "output_dir": ("Default directory for evaluation and retrieval outputs", "./outputs"),
}

# Older names accepted in paths.yaml.
_ALIASES = {"precomputed_neighbors_h5": "precomputed_h5"}


def _env_name(key: str) -> str:
    return f"GALAXY_COUNTER_{key.upper()}"


def _yaml_candidates() -> list[Path]:
    env = os.environ.get("GALAXY_COUNTER_PATHS")
    if env:
        return [Path(env)]
    return [Path.cwd() / "configs" / "paths.yaml", REPO_ROOT / "configs" / "paths.yaml"]


@lru_cache(maxsize=None)
def _load_yaml(path: str) -> dict:
    import yaml

    with open(path) as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping of key: path")
    return {_ALIASES.get(k, k): v for k, v in data.items()}


def yaml_file() -> Path | None:
    """The paths YAML that is in effect, or None."""
    for cand in _yaml_candidates():
        if cand.is_file():
            return cand
    return None


def unset_placeholder(key: str) -> str:
    """A string that explains how to set ``key``; shows up verbatim in 'file not found' errors."""
    return f"<unset: set {_env_name(key)} or '{key}' in configs/paths.yaml>"


def lookup(key: str) -> str | None:
    """Resolve ``key`` (env var, then YAML, then default). Returns None when unset."""
    if key not in KEYS:
        raise KeyError(f"unknown path key {key!r}; known keys: {sorted(KEYS)}")
    val = os.environ.get(_env_name(key))
    if val:
        return os.path.expanduser(val)
    yf = yaml_file()
    if yf is not None:
        val = _load_yaml(str(yf)).get(key)
        if val:
            return os.path.expanduser(str(val))
    return KEYS[key][1]


def get(key: str) -> str:
    """Resolve ``key``; when it is unset return :func:`unset_placeholder` instead of None.

    Module-level defaults use this so that importing a module never fails, and a
    missing file produces an error message that says which setting to fill in.
    """
    val = lookup(key)
    return val if val is not None else unset_placeholder(key)


def require(key: str, must_exist: bool = True) -> Path:
    """Resolve ``key`` and raise a helpful error if it is unset (or missing on disk)."""
    val = lookup(key)
    if val is None:
        raise FileNotFoundError(
            f"No path configured for '{key}' ({KEYS[key][0]}). "
            f"Set the environment variable {_env_name(key)} or add '{key}: /path' to configs/paths.yaml "
            f"(see configs/paths.example.yaml)."
        )
    p = Path(val)
    if must_exist and not p.exists():
        raise FileNotFoundError(f"'{key}' points to {p}, which does not exist.")
    return p


def main() -> None:
    yf = yaml_file()
    print(f"paths YAML: {yf if yf else '(none found)'}")
    for key, (desc, _default) in KEYS.items():
        val = lookup(key)
        src = "env" if os.environ.get(_env_name(key)) else ("unset" if val is None else "yaml/default")
        status = "" if val is None or Path(val).exists() else "  (does not exist)"
        print(f"{key:24s} [{src:12s}] {val if val is not None else '-'}{status}")
        print(f"{'':24s}  {desc}")


if __name__ == "__main__":
    main()
