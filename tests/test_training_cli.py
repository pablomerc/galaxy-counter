import pytest

from galaxy_counter.training import train


def test_config_layers_and_typos(tmp_path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("data:\n  batch_size: 8\nmodel:\n  image_size: 32\n")
    cfg = train.load_config(str(cfg_file), ["trainer.devices=1", "model.channel_mult=[1, 2, 2, 2]"])
    assert cfg["data"]["batch_size"] == 8 and cfg["model"]["image_size"] == 32
    assert cfg["trainer"]["devices"] == 1 and cfg["model"]["channel_mult"] == [1, 2, 2, 2]
    assert cfg["model"]["cross_attention_dim"] == 16  # untouched default
    with pytest.raises(KeyError):
        train.load_config(None, ["model.cross_atention_dim=8"])
    bad = tmp_path / "bad.yaml"
    bad.write_text("trainer:\n  max_step: 5\n")
    with pytest.raises(KeyError):
        train.load_config(str(bad))


def test_shipped_configs_resolve():
    for name in ("configs/train_paper.yaml", "configs/train_toy.yaml"):
        cfg = train.main(["--config", name, "--dry-run"])
        assert cfg["model"]["image_size"] in (32, 48)


def test_toy_training_end_to_end(generic_h5, tmp_path):
    overrides = [
        f"data.path={generic_h5}", "data.val_ratio=0.25", "data.batch_size=4",
        "model.model_channels=32", "model.cross_attention_dim=8", "model.num_integration_steps=2",
        "model.num_mse_images=2", "model.num_sample_images=1",
        "trainer.num_steps=2", "trainer.val_check_interval=2", "trainer.limit_val_batches=1",
        "trainer.checkpoint_every_n_steps=2", "trainer.accelerator=cpu",
        f"run.checkpoint_dir={tmp_path}", "logger.kind=csv",
    ]
    train.main(["--config", "configs/train_toy.yaml", *[a for o in overrides for a in ("--set", o)]])
    run_dir = next((tmp_path / "toy").iterdir())
    import yaml

    saved = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert set(saved["data"]["norm"]) == {"survey_a", "survey_b"}  # measured values are recorded
    ckpts = sorted(p.name for p in (run_dir / "checkpoints").glob("*.ckpt"))
    assert "latest-step=2.ckpt" in ckpts

    # resume to 3 steps from the 2-step checkpoint: a new run directory, training continues at step 2
    resume = [o for o in overrides if not o.startswith("trainer.num_steps")] + [
        "trainer.num_steps=3", f"run.resume_from={run_dir / 'checkpoints' / 'latest-step=2.ckpt'}",
        "trainer.checkpoint_every_n_steps=1",
    ]
    trainer = train.main(["--config", "configs/train_toy.yaml", *[a for o in resume for a in ("--set", o)]])
    assert trainer.global_step == 3
    assert len(list((tmp_path / "toy").iterdir())) == 2


def test_failed_run_does_not_leak_its_run_stamp(generic_h5, tmp_path, monkeypatch):
    import os

    monkeypatch.delenv("GALAXY_COUNTER_RUN_STAMP", raising=False)
    monkeypatch.delenv("SLURM_NTASKS", raising=False)
    bad = ["--config", "configs/train_toy.yaml", "--set", f"data.path={generic_h5}", "--set", "data.val_ratio=0.25",
           "--set", "model.model_channels=24",  # not a multiple of 32: model construction fails after the stamp is chosen
           "--set", f"run.checkpoint_dir={tmp_path}", "--set", "logger.kind=none"]
    with pytest.raises(Exception):
        train.main(bad)
    assert "GALAXY_COUNTER_RUN_STAMP" not in os.environ
