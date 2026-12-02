"""Extract the fine-tuned backbone of a training run into a ``.safetensors`` file.

The result is what ``backbone.finetuned_weights_path`` expects.

Usage:
    python -m scripts.extract_backbone_weights --run <run dir or .ckpt> --output <file.safetensors>
"""

import argparse
from os import makedirs, path

from safetensors.torch import save_file

from instok3d.utils.weights import find_weights_file, load_lightning_state_dict, subset_state_dict

BACKBONE_PREFIX = 'backbone.'


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--run', required=True, help='backbone fine-tuning run directory, or one of its checkpoints')
    parser.add_argument('--output', required=True, help='.safetensors file to write')
    parser.add_argument('--last', action='store_true', help='use last.ckpt instead of the best-score checkpoint')
    args = parser.parse_args()
    if not args.output.endswith('.safetensors'):
        raise SystemExit(f'--output must be a .safetensors file; got {args.output}.')

    checkpoint_path = find_weights_file(path.expanduser(args.run), is_best=not args.last)
    if not checkpoint_path.endswith('.ckpt'):
        raise SystemExit(f'Expected a Lightning checkpoint; found {checkpoint_path}.')
    checkpoint = load_lightning_state_dict(checkpoint_path)

    state_dict = subset_state_dict(checkpoint['state_dict'], BACKBONE_PREFIX)
    if not state_dict:
        raise SystemExit(
            f'{checkpoint_path} has no backbone weights; frozen backbones are not stored in checkpoints.'
        )

    output = path.expanduser(args.output)
    makedirs(path.dirname(path.abspath(output)), exist_ok=True)
    save_file(state_dict, output)

    num_params = sum(tensor.numel() for tensor in state_dict.values())
    print(f'Checkpoint: {checkpoint_path} (epoch {checkpoint.get("epoch")})')
    print(f'Saved {len(state_dict)} tensors ({num_params:,} values) to {output}.')


if __name__ == '__main__':
    main()
