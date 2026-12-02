import pytest

from galaxy_counter import paths


def test_env_var_wins_over_yaml(tmp_path, monkeypatch):
    cfg = tmp_path / "paths.yaml"
    cfg.write_text("neighbors_h5: /from/yaml.h5\nprecomputed_neighbors_h5: /old/alias.vds\n")
    monkeypatch.setenv("GALAXY_COUNTER_PATHS", str(cfg))
    paths._load_yaml.cache_clear()
    assert paths.lookup("neighbors_h5") == "/from/yaml.h5"
    assert paths.lookup("precomputed_h5") == "/old/alias.vds"  # old key name still accepted
    monkeypatch.setenv("GALAXY_COUNTER_NEIGHBORS_H5", "/from/env.h5")
    assert paths.lookup("neighbors_h5") == "/from/env.h5"


def test_unset_path_explains_itself(tmp_path, monkeypatch):
    monkeypatch.setenv("GALAXY_COUNTER_PATHS", str(tmp_path / "missing.yaml"))
    monkeypatch.delenv("GALAXY_COUNTER_MMU_IMAGES_H5", raising=False)
    assert paths.lookup("mmu_images_h5") is None
    assert "GALAXY_COUNTER_MMU_IMAGES_H5" in paths.get("mmu_images_h5")
    with pytest.raises(FileNotFoundError, match="GALAXY_COUNTER_MMU_IMAGES_H5"):
        paths.require("mmu_images_h5")
    with pytest.raises(KeyError):
        paths.lookup("not_a_key")
