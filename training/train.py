import argparse
import os
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.config import build_run_config
from training.trainer import Trainer, run_training
from training.utils import set_seed


def _inject_seed_into_paths(cfg, seed):
    ckpt = cfg['checkpoints']
    seed_dir = f'seed{seed}'

    ckpt['running_dir'] = os.path.join(ckpt['running_dir'], seed_dir, '')

    final_dir, final_name = os.path.split(ckpt['final_path'])
    ckpt['final_path'] = os.path.join(final_dir, seed_dir, final_name)

    if 'resume_path' in ckpt:
        resume_name = os.path.basename(ckpt['resume_path'])
        ckpt['resume_path'] = os.path.join(ckpt['running_dir'], resume_name)


def main():
    parser = argparse.ArgumentParser(description='Geothermal surrogate training')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to YAML config file')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--benchmark', action='store_true',
                        help='Time one full-depth training epoch without logging or saving a checkpoint')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    _inject_seed_into_paths(cfg, args.seed)

    if args.benchmark:
        set_seed(args.seed)
        Trainer(build_run_config(cfg, args)).benchmark_epoch()
        return

    running_dir = cfg['checkpoints']['running_dir']
    resume_path = cfg['checkpoints'].get(
        'resume_path',
        os.path.join(running_dir, 'resume_checkpoint.pt'),
    )

    run_training(cfg, args, resume_path=resume_path)


if __name__ == '__main__':
    main()
