"""Base class of the benchmark evaluators."""

from abc import ABC, abstractmethod
from typing import List, Union

import lightning.pytorch as pl
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


class Evaluator(ABC):
    """Runs ``step`` on every batch of a loader on a single device and hands the outputs to ``result``."""

    def __init__(self, progress_bar: bool = True):
        super().__init__()
        self.progress_bar: bool = progress_bar

    @abstractmethod
    def step(self, batch, batch_idx):
        """Evaluate one batch; a returned dict is collected for ``result``."""
        raise NotImplementedError

    def result(self, results):
        """Called once after the last batch with ``{key: [value of every step]}`` (None without outputs)."""

    @torch.no_grad()
    def run(self,
            loader: DataLoader,
            data_indices: Union[List[int], int, str, None] = None,
            device: str = 'cuda',
            seed: int = 0,
            ):
        """
        Args:
            data_indices: samples to evaluate: an int, a list, ``"0,8,16"`` or ``"0-39"`` (inclusive);
                None evaluates every sample.
        """
        if data_indices is not None:
            data_indices = _parse_data_indices(data_indices)
            for idx in data_indices:
                assert 0 <= idx < len(loader.dataset), f'invalid data index {idx} ({len(loader.dataset)} samples)'
            loader = DataLoader(loader.dataset, sampler=data_indices, batch_size=1, collate_fn=loader.collate_fn)

        # Every module held by the evaluator runs on the evaluation device, in eval mode.
        for module in vars(self).values():
            if isinstance(module, nn.Module):
                module.to(device)
                module.eval()

        pl.seed_everything(seed)
        results = None
        for batch_idx, batch in enumerate(tqdm(loader) if self.progress_bar else loader):
            output = self.step(_to_device(batch, device), batch_idx)
            if not output:
                continue
            if results is None:
                results = {key: [] for key in output}
            for key, value in output.items():
                results[key].append(value)

        self.result(results)


def _parse_data_indices(data_indices) -> List[int]:
    if isinstance(data_indices, int):
        return [data_indices]
    if not isinstance(data_indices, str):
        return [int(x) for x in data_indices]

    indices = []
    for token in data_indices.split(','):
        token = token.strip()
        if '-' in token:
            start, end = token.split('-')
            indices.extend(range(int(start), int(end) + 1))
        else:
            indices.append(int(token))
    return indices


def _to_device(batch, device):
    if isinstance(batch, dict):
        return {key: _to_device(value, device) for key, value in batch.items()}
    if isinstance(batch, (list, tuple)):
        return [_to_device(value, device) for value in batch]
    if hasattr(batch, 'to') and callable(batch.to):
        return batch.to(device)
    return batch
