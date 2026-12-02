"""Run the pinned teacher curriculum on CUDA; this is an exploratory adapter."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

# This file is frozen next to the independently archived project source.
BUNDLE = Path(__file__).resolve().parent
SOURCE = BUNDLE / 'source'
sys.path.insert(0, str(SOURCE))

import numpy as np
import torch
from stable_baselines3 import PPO
from pokemon_game import curriculum_experiment as experiment
from pokemon_game.demonstrations import teacher_training


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def native(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return None


def configure(output):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; refusing CPU fallback')
    output = Path(output).resolve()
    original_guided = teacher_training.TeacherGuidedPPO

    class CudaTeacherLoader(PPO):
        @classmethod
        def load(cls, path, *args, **kwargs):
            kwargs['device'] = 'cuda'
            model = super().load(path, *args, **kwargs)
            if model.device.type != 'cuda':
                raise RuntimeError('Teacher did not load on CUDA')
            return model

    class CudaTeacherStudent(original_guided):
        def __init__(self, *args, **kwargs):
            kwargs.update(device='cuda', verbose=1, tensorboard_log=str(output / 'tensorboard'))
            super().__init__(*args, **kwargs)
            if self.device.type != 'cuda':
                raise RuntimeError('Student did not initialize on CUDA')

        def train(self):
            super().train()  # Includes the existing periodic teacher distillation.
            values = {str(k): native(v) for k, v in self.logger.name_to_value.items()
                      if str(k).startswith('train/')}
            values.update(timesteps=int(self.num_timesteps), device=str(self.device),
                          gpu_allocated_bytes=int(torch.cuda.memory_allocated()),
                          gpu_reserved_bytes=int(torch.cuda.memory_reserved()))
            with (output / 'ppo_diagnostics.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(values, allow_nan=False) + '\n')

    experiment.PPO = CudaTeacherLoader
    teacher_training.TeacherGuidedPPO = CudaTeacherStudent


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output', required=True, type=Path)
    args, _ = parser.parse_known_args()
    configure(args.output)
    experiment.main()


if __name__ == '__main__':
    main()
