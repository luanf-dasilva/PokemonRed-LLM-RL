"""Run the existing 16-fact diagnostic with FP32 parameters and Adam states."""
import argparse
import functools
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


class OffloadedAdamW:
    """Keep FP32 Adam state and master weights on CPU, with an FP32 model on GPU."""
    original_optimizer = None

    def __init__(self, parameters, **kwargs):
        import torch
        if self.original_optimizer is None:
            raise RuntimeError('Original AdamW implementation is not configured')
        self.parameters = list(parameters)
        self.master = [torch.nn.Parameter(p.detach().to('cpu').clone(), requires_grad=True) for p in self.parameters]
        self.optimizer = self.original_optimizer(self.master, **kwargs, foreach=False)
        self.state = {}

    def zero_grad(self, set_to_none=True):
        for parameter in self.parameters:
            parameter.grad = None if set_to_none else (parameter.grad.zero_() if parameter.grad is not None else None)
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def step(self):
        import torch
        for parameter, master in zip(self.parameters, self.master):
            master.grad = None if parameter.grad is None else parameter.grad.detach().to('cpu').clone()
        self.optimizer.step()
        with torch.no_grad():
            for parameter, master in zip(self.parameters, self.master):
                if master.grad is not None:
                    parameter.copy_(master)
                if master in self.optimizer.state:
                    self.state[parameter] = self.optimizer.state[master]


def temperature():
    temperatures = []
    for zone in Path('/sys/class/thermal').glob('thermal_zone*'):
        try:
            name = (zone / 'type').read_text().strip()
            if name in ('x86_pkg_temp', 'TCPU', 'TCPU_PCI'):
                temperatures.append(float((zone / 'temp').read_text().strip()) / 1000)
        except (OSError, ValueError):
            continue
    if not temperatures:
        raise RuntimeError('No CPU package thermal sensor found')
    return max(temperatures)


def child(args):
    import torch
    from pokemon_rag import memo_overfit
    OffloadedAdamW.original_optimizer = torch.optim.AdamW
    torch.optim.AdamW = OffloadedAdamW if args.offload_optimizer else functools.partial(torch.optim.AdamW, foreach=False)
    sys.argv = ['memo_overfit', '--base-model', str(args.base_model), '--output', str(args.output),
                '--epochs', '10', '--dtype', 'float32', '--device', 'cuda']
    memo_overfit.main()
    (args.output / 'precision_execution.json').write_text(json.dumps({
        'model_parameters': 'float32 on CUDA',
        'optimizer': ('float32 CPU-offloaded AdamW with float32 CPU master weights' if args.offload_optimizer
                      else 'float32 CUDA AdamW with foreach disabled'),
        'comparison_note': 'Optimizer placement and implementation differ from the earlier BF16 CUDA diagnostic.'},
        indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--events', type=Path, required=True)
    parser.add_argument('--hot', type=float, default=88.0)
    parser.add_argument('--cool', type=float, default=80.0)
    parser.add_argument('--stable-seconds', type=float, default=10.0)
    parser.add_argument('--offload-optimizer', action='store_true', help='Keep FP32 Adam state on CPU')
    parser.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.base_model = args.base_model.resolve(strict=True)
    args.output = args.output.resolve()
    if args.child:
        child(args)
        return
    if args.output.exists() or args.events.exists():
        raise FileExistsError('Choose new output and event paths')
    if not 40 <= args.cool < args.hot <= 95 or args.stable_seconds < 1:
        raise ValueError('Thermal thresholds must satisfy 40 <= cool < hot <= 95')
    args.events.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
           'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'}
    command = [sys.executable, '-u', '-m', 'pokemon_rag.knowledge.fp32_diagnostic', '--child',
               '--base-model', str(args.base_model), '--output', str(args.output), '--events', str(args.events)]
    if args.offload_optimizer:
        command.append('--offload-optimizer')
    with args.events.open('x', encoding='utf-8') as stream:
        def log(event, **details):
            stream.write(json.dumps({'time': time.time(), 'event': event, **details}) + '\n')
            stream.flush()
        # Wait for a cool start; never pause or signal the existing PPO job.
        stable_since = None
        while True:
            temp = temperature()
            stable_since = (stable_since or time.monotonic()) if temp <= args.cool else None
            if stable_since is not None and time.monotonic() - stable_since >= args.stable_seconds:
                break
            log('waiting_for_cool_start', temperature=temp)
            time.sleep(2)
        proc = subprocess.Popen(command, env=env, start_new_session=True)
        paused = False
        log('started', child_pid=proc.pid, temperature=temp, hot=args.hot, cool=args.cool,
            optimizer='CPU-offloaded FP32 AdamW' if args.offload_optimizer else 'CUDA FP32 AdamW')
        try:
            while proc.poll() is None:
                temp = temperature()
                if not paused and temp >= args.hot:
                    os.killpg(proc.pid, signal.SIGSTOP)
                    paused = True
                    stable_since = None
                    log('paused', temperature=temp)
                elif paused:
                    stable_since = (stable_since or time.monotonic()) if temp <= args.cool else None
                    if stable_since is not None and time.monotonic() - stable_since >= args.stable_seconds:
                        os.killpg(proc.pid, signal.SIGCONT)
                        paused = False
                        log('resumed', temperature=temp)
                time.sleep(1)
            log('child_exited', returncode=proc.returncode)
            if proc.returncode:
                raise SystemExit(proc.returncode)
        finally:
            if proc.poll() is None:
                if paused:
                    os.killpg(proc.pid, signal.SIGCONT)
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait()


if __name__ == '__main__':
    main()
