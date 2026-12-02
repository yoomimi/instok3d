"""Evaluate a model directory or a training run.

    python evaluate.py config/eval_scannet_2view.yaml load=pretrained/instok3d_scannet_2view [key=value ...]

The evaluation config provides the data and the evaluator; the model, backbone and solver
sections come from ``<load>/config.yaml``. Results are written to ``<load>/outputs/``.
"""

from os import path

from omegaconf import OmegaConf

from instok3d.build import build_datamodule, build_evaluator, build_solver_from_config
from instok3d.config import CONFIG_NAME, apply_overrides, parse_args
from instok3d.utils.weights import (
    CHECKPOINT_DIR, find_weights_file, load_lightning_state_dict, load_safetensors_state_dict,
    subset_state_dict,
)

_MODEL_SECTIONS = ('backbone', 'model', 'solver', 'teacher')


def main():
    cfg, model_dir = load_eval_config()

    dm = build_datamodule(cfg.data)
    solver = build_solver_from_config(cfg)
    for module in solver.modules():
        if hasattr(module, 'load_pretrained_weights'):
            module.load_pretrained_weights()

    # A weights file passed as load= is used as is; a directory gives its best / last weights.
    weights_path = find_weights_file(cfg.load, is_best=cfg.is_best)
    print(f'Loading weights from {weights_path}')
    load_weights(solver, weights_path)
    solver.eval()

    evaluator = build_evaluator(cfg.eval, solver, output_dir=model_dir)
    evaluator.run(dm.test_dataloader(), data_indices=cfg.data_indices, device=cfg.device, seed=cfg.seed)


def load_eval_config():
    """The evaluation config merged with the model sections of ``<load>/config.yaml``."""
    cfg, overrides = parse_args()
    load = dict(item.split('=', 1) for item in overrides if '=' in item).get('load', cfg.load)
    if load is None:
        raise SystemExit('Pass the model directory or training run with load=<dir>.')
    if not path.exists(load):
        raise SystemExit(f'load={load} does not exist.')
    if path.isdir(load):
        model_dir = load
    else:
        # A weights file: its model directory, or the training run of checkpoints/<name>.ckpt.
        model_dir = path.dirname(load)
        in_run = not path.exists(path.join(model_dir, CONFIG_NAME))
        if in_run and path.basename(model_dir) == CHECKPOINT_DIR:
            model_dir = path.dirname(model_dir)
    if not path.exists(path.join(model_dir, CONFIG_NAME)):
        raise SystemExit(f'load={load}: no {CONFIG_NAME} found in {model_dir}.')

    model_cfg = OmegaConf.load(path.join(model_dir, CONFIG_NAME))
    for section in _MODEL_SECTIONS:
        if section in model_cfg:
            cfg[section] = model_cfg[section]
    return apply_overrides(cfg, overrides), model_dir


def load_weights(solver, weights_path: str):
    if weights_path.endswith('.safetensors'):
        solver.model.load_state_dict(load_safetensors_state_dict(weights_path))
        return

    state_dict = load_lightning_state_dict(weights_path)['state_dict']
    solver.model.load_state_dict(subset_state_dict(state_dict, 'model.'))
    # Only a backbone that is being fine-tuned is stored in checkpoints.
    backbone_state_dict = subset_state_dict(state_dict, 'backbone.')
    if len(backbone_state_dict) > 0:
        solver.backbone.load_state_dict(backbone_state_dict)


if __name__ == '__main__':
    main()
