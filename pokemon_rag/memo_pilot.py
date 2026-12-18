"""Run a small, unreviewed MeMo pilot using a dedicated local Ollama server."""
import argparse
import ctypes
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parent.parent
MODEL = 'qwen3.5:4b-q4_K_M'


def parent_death_signal():
    """Stop directly launched subprocesses if the pilot process disappears."""
    parent = os.getppid()
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'prctl(PR_SET_PDEATHSIG) failed')
    if os.getppid() != parent:
        os.kill(os.getpid(), signal.SIGKILL)


def create_model_store(source, target):
    """Create an isolated writable manifest store with read-only blob links."""
    relative = Path('manifests/registry.ollama.ai/library/qwen3.5/4b-q4_K_M')
    source, target = Path(source), Path(target)
    manifest = json.loads((source / relative).read_text())
    (target / relative).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source / relative, target / relative)
    (target / 'blobs').mkdir()
    for entry in [manifest['config'], *manifest['layers']]:
        filename = entry['digest'].replace(':', '-', 1)
        blob = (source / 'blobs' / filename).resolve(strict=True)
        (target / 'blobs' / filename).symlink_to(blob)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--base-model', required=True, type=Path)
    parser.add_argument('--ollama-models', type=Path, default=Path('/usr/share/ollama/.ollama/models'))
    parser.add_argument('--port', type=int, default=11435)
    parser.add_argument('--max-chunks', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=1)
    args = parser.parse_args()
    output, base = args.output.resolve(), args.base_model.resolve(strict=True)
    if output.exists() or args.max_chunks < 1 or args.epochs < 1 or not 1 <= args.port <= 65535:
        raise ValueError('Output must be new and pilot settings must be positive')
    ollama = shutil.which('ollama')
    if ollama is None:
        raise RuntimeError('Ollama executable is not installed')
    # Fail rather than connecting to or modifying an unrelated running service.
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', args.port))
    output.mkdir(parents=True)
    status = output / 'status.json'

    def set_status(stage, **details):
        payload = {'stage': stage, **details}
        temporary = status.with_suffix('.tmp')
        temporary.write_text(json.dumps(payload, indent=2) + '\n')
        os.replace(temporary, status)
        print('[MeMo pilot]', json.dumps(payload), flush=True)

    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'OPENBLAS_NUM_THREADS': '1', 'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'}
    server = None
    try:
        set_status('preparing', limitations=['Generated reflections are not human-reviewed.',
                   'This is a functional pilot, not a validated knowledge model.'])
        store = output / 'ollama-models'
        create_model_store(args.ollama_models, store)
        server_env = {**env, 'OLLAMA_HOST': f'127.0.0.1:{args.port}', 'OLLAMA_MODELS': str(store)}
        with (output / 'ollama.log').open('w') as server_log:
            server = subprocess.Popen([ollama, 'serve'], cwd=ROOT, env=server_env,
                                      stdout=server_log, stderr=subprocess.STDOUT,
                                      preexec_fn=parent_death_signal)
            deadline = time.monotonic() + 300
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f'Dedicated Ollama server exited ({server.returncode}); see ollama.log')
                try:
                    if requests.get(f'http://127.0.0.1:{args.port}/', timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError('Dedicated Ollama server did not become ready')
                time.sleep(1)
            set_status('generating_reflections', chunks=args.max_chunks, generator=MODEL)
            subprocess.run([sys.executable, '-u', '-m', 'pokemon_rag.memo_data', '--model', MODEL,
                '--url', f'http://127.0.0.1:{args.port}/api/chat', '--timeout', '900',
                '--max-chunks', str(args.max_chunks), '--output', str(output / 'reflections.jsonl')],
                cwd=ROOT, env=env, check=True, preexec_fn=parent_death_signal)
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            server = None
        set_status('training_memory', base_model=str(base), epochs=args.epochs, dtype='bfloat16', device='cuda',
                   data_review='model-checked only; human review pending')
        subprocess.run([sys.executable, '-u', '-m', 'pokemon_rag.memo_train', '--dataset',
            str(output / 'reflections.jsonl'), '--base-model', str(base), '--output', str(output / 'memory'),
            '--epochs', str(args.epochs), '--device', 'cuda', '--dtype', 'bfloat16'], cwd=ROOT, env=env, check=True,
            preexec_fn=parent_death_signal)
        set_status('comparing_memory_and_rag', correctness='manual review required')
        subprocess.run([sys.executable, '-u', '-m', 'pokemon_rag.compare_knowledge', '--memory-model',
            str(output / 'memory'), '--memory-device', 'cuda', '--output', str(output / 'comparison.json')],
            cwd=ROOT, env=env, check=True, preexec_fn=parent_death_signal)
        set_status('complete', comparison=str(output / 'comparison.json'),
                   correctness='not scored; manual factual review required')
    except Exception as exc:
        set_status('failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == '__main__':
    main()
