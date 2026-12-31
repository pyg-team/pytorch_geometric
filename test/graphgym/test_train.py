import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from torch_geometric.graphgym.config import cfg
from torch_geometric.graphgym.train import train
from torch_geometric.testing import withPackage


@withPackage('yacs', 'pytorch_lightning')
@pytest.mark.parametrize('auto_resume', [False, True])
def test_auto_resume(tmp_path, monkeypatch, auto_resume):
    import pytorch_lightning as pl

    monkeypatch.setitem(cfg, 'out_dir', str(tmp_path))
    monkeypatch.setitem(cfg, 'run_dir', str(tmp_path))
    monkeypatch.setitem(cfg, 'accelerator', 'cpu')
    monkeypatch.setitem(cfg.train, 'enable_ckpt', True)
    # The first run has no checkpoint to resume from.
    monkeypatch.setitem(cfg.train, 'auto_resume', True)
    monkeypatch.setitem(cfg.optim, 'max_epoch', 1)

    class Model(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(1, 1)
            self.steps = []

        def training_step(self, batch, batch_idx):
            if not self.steps:
                self.start_weight = self.layer.weight.detach().clone()
            self.steps.append((self.current_epoch, self.global_step))
            x, = batch
            return self.layer(x).square().mean()

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.01, momentum=0.9)

        def test_step(self, batch, batch_idx):
            pass

    class DataModule(pl.LightningDataModule):
        def train_dataloader(self):
            return DataLoader(TensorDataset(torch.ones(4, 1)), batch_size=2)

        def test_dataloader(self):
            return self.train_dataloader()

    trainer_config = dict(
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
    )
    datamodule = DataModule()
    model = Model()
    train(model, datamodule, logger=False, trainer_config=trainer_config)
    assert model.steps == [(0, 0), (0, 1)]
    assert len(list((tmp_path / 'ckpt').glob('*.ckpt'))) == 1

    # A fresh run in the same directory writes a more recent checkpoint.
    monkeypatch.setitem(cfg.train, 'auto_resume', False)
    monkeypatch.setitem(cfg.optim, 'max_epoch', 2)
    model = Model()
    train(model, datamodule, logger=False, trainer_config=trainer_config)
    assert model.steps == [(0, 0), (0, 1), (1, 2), (1, 3)]
    assert len(list((tmp_path / 'ckpt').glob('*.ckpt'))) == 2
    saved_weight = model.layer.weight.detach().clone()

    monkeypatch.setitem(cfg.train, 'auto_resume', auto_resume)
    monkeypatch.setitem(cfg.optim, 'max_epoch', 3)
    model = Model()
    train(model, datamodule, logger=False, trainer_config=trainer_config)
    if auto_resume:
        assert model.steps == [(2, 4), (2, 5)]
        torch.testing.assert_close(model.start_weight, saved_weight)
    else:
        assert model.steps == [(0, 0), (0, 1), (1, 2), (1, 3), (2, 4), (2, 5)]
