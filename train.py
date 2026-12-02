"""Train a model.

    python train.py config/train_tokenizer_scannet_2view.yaml name=<run> [key=value ...]

The run is written to ``logs/<name>/`` (``config.yaml``, ``checkpoints/``, logs).
"""

import os
from os import path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from lightning.pytorch.utilities import rank_zero_only
from omegaconf import OmegaConf

from instok3d.build import build_datamodule, build_solver_from_config
from instok3d.config import CONFIG_NAME, load_config
from instok3d.utils.weights import find_best_checkpoint, load_model_state_dict

OUTPUT_DIR = 'logs'
CHECKPOINT_DIR = 'checkpoints'

# Modules that exist only in the joint (Stage 2) model and may be absent from `init_from`.
_GROUP_HEAD_PREFIXES = (
    'instance_query',
    'instance_encoder.',
    'anchor_assign_proj.',
    'query_assign_proj.',
    'logit_scale',
)


def main():
    cfg = load_config()
    if (cfg.name is None) and not cfg.debug:
        raise SystemExit('Name the run with name=<run> (or pass debug=true for a quick check).')
    run_dir = None if cfg.debug else path.join(OUTPUT_DIR, cfg.name)

    pl.seed_everything(cfg.seed)
    print_available_devices()
    if run_dir is not None:
        save_config(cfg, run_dir)

    dm = build_datamodule(cfg.data)
    solver = build_solver_from_config(cfg)
    for module in solver.modules():
        if hasattr(module, 'load_pretrained_weights'):
            module.load_pretrained_weights()
    if cfg.debug:
        solver.enable_debug_mode()
        dm.enable_debug_mode()

    checkpoint_path = None if run_dir is None else get_resume_checkpoint_path(run_dir, cfg.resume)
    if checkpoint_path is not None:
        print(f'Resuming from {checkpoint_path}.')
        if cfg.init_from is not None:
            print('init_from is ignored because the run is resumed.')
    elif cfg.init_from is not None:
        init_model_weights(solver.model, str(cfg.init_from))

    trainer = build_trainer(cfg, run_dir)
    trainer.fit(model=solver, datamodule=dm, ckpt_path=checkpoint_path)


@rank_zero_only
def print_available_devices():
    for device in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(device)
        print(f'GPU {device}: {props.name} ({props.total_memory / 1024 ** 3:.0f} GB)')


@rank_zero_only
def save_config(cfg, run_dir: str):
    os.makedirs(run_dir, exist_ok=True)
    OmegaConf.save(cfg, path.join(run_dir, CONFIG_NAME), resolve=True)


def build_trainer(cfg, run_dir) -> pl.Trainer:
    """Lightning trainer of a run; a debug run has no logger and writes no checkpoints."""
    params = OmegaConf.to_container(cfg.trainer, resolve=True)
    use_multi_gpu = ((cfg.gpus == -1) or (cfg.gpus > 1)) and (torch.cuda.device_count() >= 2)
    if cfg.debug:
        return pl.Trainer(devices=1, logger=False, fast_dev_run=True, **params)
    if use_multi_gpu:
        params.setdefault('strategy', 'ddp')

    checkpoint_callback = ModelCheckpoint(
        dirpath=path.join(run_dir, CHECKPOINT_DIR),
        filename='best-{epoch}-{score:.4f}',
        monitor='score',
        mode='max',
        save_top_k=1,
        save_last=True,
    )
    checkpoint_callback.CHECKPOINT_NAME_LAST = 'last'
    return pl.Trainer(
        devices=cfg.gpus, logger=build_logger(cfg, run_dir), callbacks=[checkpoint_callback], **params,
    )


def build_logger(cfg, run_dir: str):
    if cfg.logger == 'wandb':
        return WandbLogger(
            save_dir=run_dir,
            name=cfg.name,
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            config=OmegaConf.to_container(cfg, resolve=True),
        )
    if cfg.logger == 'csv':
        return CSVLogger(save_dir=run_dir, name='csv_logs')
    raise ValueError(f'logger must be "csv" or "wandb"; got {cfg.logger!r}')


def get_resume_checkpoint_path(run_dir: str, resume):
    """Checkpoint to resume from: `resume` is true / 'last', 'best', a path, or null / false."""
    checkpoint_dir = path.join(run_dir, CHECKPOINT_DIR)
    if (resume is None) or (resume is False):
        return None

    if resume == 'best':
        checkpoint_file = find_best_checkpoint(checkpoint_dir)
        return path.join(checkpoint_dir, checkpoint_file) if checkpoint_file is not None else None
    if (resume == 'last') or (resume is True):
        checkpoint_path = path.join(checkpoint_dir, 'last.ckpt')
        return checkpoint_path if path.exists(checkpoint_path) else None
    return resume


def init_model_weights(model: torch.nn.Module, init_from: str):
    """Initialise the model from a run directory, a model directory, a checkpoint or a safetensors file."""
    init_from = path.expanduser(init_from)
    print(f'Initializing model weights from {init_from}.')
    state_dict = load_model_state_dict(init_from, is_best=True)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    if len(unexpected) > 0:
        raise RuntimeError(f'Unexpected keys in init_from weights: {unexpected}')
    not_allowed = [key for key in missing if not key.startswith(_GROUP_HEAD_PREFIXES)]
    if len(not_allowed) > 0:
        raise RuntimeError(f'Missing keys in init_from weights: {not_allowed}')
    if len(missing) > 0:
        print(f'{len(missing)} group-head parameters are newly initialized.')


if __name__ == '__main__':
    main()
