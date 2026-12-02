"""Export a training run as a model directory: ``config.yaml`` + ``model.safetensors``.

Usage:
    python -m scripts.export_model --run logs/<run> --output pretrained/<name>
"""

import argparse
import shutil
from os import makedirs, path

from safetensors.torch import save_file

from instok3d.config import CONFIG_NAME
from instok3d.utils.weights import SAFETENSORS_NAME, find_weights_file, load_model_state_dict


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--run', required=True, help='training run directory (config.yaml + checkpoints/)')
    parser.add_argument('--output', required=True, help='model directory to write')
    parser.add_argument('--last', action='store_true', help='export last.ckpt instead of the best-score checkpoint')
    args = parser.parse_args()

    weights_path = find_weights_file(args.run, is_best=not args.last)
    state_dict = load_model_state_dict(args.run, is_best=not args.last)

    makedirs(args.output, exist_ok=True)
    shutil.copyfile(path.join(args.run, CONFIG_NAME), path.join(args.output, CONFIG_NAME))
    save_file(state_dict, path.join(args.output, SAFETENSORS_NAME))

    num_params = sum(tensor.numel() for tensor in state_dict.values())
    print(f'Exported {weights_path} ({num_params:,} values) to {args.output}.')


if __name__ == '__main__':
    main()
