import math

import pytest
import torch

from galaxy_counter.models.flow_matching import ConditionalFlowMatchingModule


def _batch(b=3, k=4, c=3, s=32, surveys=("a", "b")):
    torch.manual_seed(0)
    masks = torch.ones(b, k, dtype=torch.bool)
    masks[0, 2:] = False
    meta = [{"anchor_survey": surveys[i % 2]} for i in range(b)]
    return torch.randn(b, c, s, s), torch.randn(b, c, s, s), torch.randn(b, k, c, s, s), masks, meta


def _model(kw, **extra):
    torch.manual_seed(0)
    return ConditionalFlowMatchingModule(in_channels=3, cond_channels=3, image_size=32, **kw, **extra)


def test_shapes_loss_and_sampling(tiny_model_kwargs):
    m = _model(tiny_model_kwargs, survey_names=("a", "b"))
    x1, sg, si, masks, meta = _batch()
    assert m.encoder_1(sg).shape == (3, 1, 8)   # 32x32 input -> 1x1 ResNet map -> 1 token of dim 8
    loss = m.compute_loss((x1, sg, si, masks, meta))
    assert torch.isfinite(loss) and set(m._loss_by_survey) == {"a", "b"}
    out = m.sample(sg, si, masks, num_steps=2)
    assert out.shape == x1.shape


def test_padded_neighbours_are_ignored(tiny_model_kwargs):
    m = _model(tiny_model_kwargs).eval()
    x1, sg, si, masks, _ = _batch()
    t = torch.full((3,), 0.3)
    garbage = si.clone()
    garbage[0, 2:] = 1e3  # change only the padded slots of example 0
    with torch.no_grad():
        v1 = m(x1, t, sg, si, masks)
        v2 = m(x1, t, sg, garbage, masks)
    assert torch.allclose(v1, v2, atol=1e-5)


def test_unknown_lr_schedule_is_rejected(tiny_model_kwargs):
    with pytest.raises(ValueError):
        _model(tiny_model_kwargs, lr_schedule="warmup")


@pytest.mark.parametrize("schedule", ["paper", "cosine", "linear", "constant"])
def test_lr_schedules(tiny_model_kwargs, schedule, tmp_path):
    """LR in effect at each of 4 steps, with one batch per epoch."""
    import pytorch_lightning as pl
    from torch.utils.data import DataLoader

    batch = _batch(b=2)
    data = [tuple(x[i] for x in batch) for i in range(2)]

    def collate(items):
        return tuple(torch.stack([it[j] for it in items]) for j in range(4)) + ([it[4] for it in items],)

    seen = []

    class RecordLR(pl.Callback):
        def on_train_batch_start(self, trainer, *args):
            seen.append(trainer.optimizers[0].param_groups[0]["lr"])

    m = _model(tiny_model_kwargs, lr_schedule=schedule, survey_names=("a", "b"))
    trainer = pl.Trainer(max_steps=4, logger=False, enable_checkpointing=False, enable_progress_bar=False,
                         enable_model_summary=False, accelerator="cpu", limit_val_batches=0,
                         callbacks=[RecordLR()], default_root_dir=str(tmp_path))
    trainer.fit(m, DataLoader(data, batch_size=2, collate_fn=collate))
    lr = m.lr
    expected = {
        # the published runs: CosineAnnealingLR(T_max=max_epochs=-1) alternates lr, 0, lr, 0 per epoch
        "paper": [lr, 0.0, lr, 0.0],
        "cosine": [lr * (1 + math.cos(math.pi * i / 4)) / 2 for i in range(4)],
        "linear": [lr * (1 - i / 4) for i in range(4)],
        "constant": [lr] * 4,
    }[schedule]
    assert seen == pytest.approx(expected, abs=1e-12)
