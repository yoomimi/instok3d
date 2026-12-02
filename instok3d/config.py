"""Configuration: one YAML file per experiment plus ``key=value`` command-line overrides."""

import sys
from typing import Sequence, Tuple

from omegaconf import DictConfig, OmegaConf

CONFIG_NAME = 'config.yaml'


def parse_args(argv: Sequence[str] = None) -> Tuple[DictConfig, Sequence[str]]:
    """Split ``<config.yaml> [key=value ...]`` into the loaded config and the overrides."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) == 0 or '=' in argv[0]:
        raise SystemExit(f'usage: python {sys.argv[0]} <config.yaml> [key=value ...]')
    return OmegaConf.load(argv[0]), argv[1:]


def apply_overrides(cfg: DictConfig, overrides: Sequence[str]) -> DictConfig:
    """Apply dotted overrides such as ``data.batch_size=8`` or ``trainer.max_steps=100``.

    The first component of a key must be a section or option of the config file.
    """
    for override in overrides:
        key, sep, value = override.partition('=')
        if not sep or key.split('.')[0] not in cfg:
            raise SystemExit(f'Unknown config key: {override}')
        # OmegaConf parses the value (numbers, booleans, null, lists).
        value = OmegaConf.from_dotlist([f'value={value}']).value
        OmegaConf.update(cfg, key, value, force_add=True)
    return cfg


def load_config(argv: Sequence[str] = None) -> DictConfig:
    cfg, overrides = parse_args(argv)
    return apply_overrides(cfg, overrides)
