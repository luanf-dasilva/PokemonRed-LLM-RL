"""Prepare a resumable, corpus-wide MeMo checkpoint for exploratory planning."""
import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

from pokemon_rag.memo_data import ask_model, synthesize
from pokemon_rag.memo_pilot import MODEL, create_model_store, parent_death_signal
from pokemon_rag.retrieval_experiments import generation_one_verified


ROOT = Path(__file__).resolve().parent.parent


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    os.replace(tmp, path)


def generate_chunks(chunks, destination, generate):
    """Persist only complete chunks, so interruptions can safely resume."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for index, chunk in enumerate(chunks):
        path = destination / f'{index:04d}.json'
        if path.exists():
            saved = json.loads(path.read_text())
            if saved['id'] != chunk['id']:
                raise ValueError('Saved chunk does not match the current corpus')
            print(f'[Memory] Reusing chunk {index + 1}/{len(chunks)}: {chunk["id"]}', flush=True)
            continue
        print(f'[Memory] Generating chunk {index + 1}/{len(chunks)}: {chunk["id"]}', flush=True)
        records = synthesize([chunk], generate=generate)
        write_json(path, {'id': chunk['id'], 'records': records})
        print(f'[Memory] Saved {len(records)} reflection pairs.', flush=True)
    records, seen = [], set()
    for index in range(len(chunks)):
        saved = json.loads((destination / f'{index:04d}.json').read_text())
        for row in saved['records']:
            key = (row['question'].casefold(), row['answer'].casefold())
            if key not in seen:
                records.append(row)
                seen.add(key)
    if not records:
        raise ValueError('No usable reflections were produced')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--base-model', required=True, type=Path)
    parser.add_argument('--chunks', type=Path, default=ROOT / 'pokemon_rag/data/expanded-bulbapedia-clean/chunks.json')
    parser.add_argument('--ollama-models', type=Path, default=Path('/usr/share/ollama/.ollama/models'))
    parser.add_argument('--port', type=int, default=11436)
    parser.add_argument('--epochs', type=int, default=1)
    args = parser.parse_args()
    output, base, corpus = args.output.resolve(), args.base_model.resolve(strict=True), args.chunks.resolve(strict=True)
    if args.epochs < 1 or not 1 <= args.port <= 65535:
        parser.error('Epochs and port must be positive')
    ollama = shutil.which('ollama')
    if not ollama:
        raise RuntimeError('Ollama is required')
    chunks = [c for c in json.loads(corpus.read_text()) if generation_one_verified(c)]
    if not chunks:
        raise ValueError('No eligible corpus chunks')
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(corpus.read_bytes()).hexdigest()
    manifest = {'corpus_sha256': fingerprint, 'base_model': str(base), 'generator': MODEL,
                'eligible_chunks': len(chunks), 'epochs': args.epochs,
                'limits': ['Model-generated and model-checked only; factual review required.',
                           'Per-chunk generation does not include cross-document synthesis.']}
    path = output / 'preparation.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Existing preparation settings do not match; choose a new output')
    write_json(path, manifest)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', args.port))
    store = output / 'ollama-models'
    if not store.exists():
        create_model_store(args.ollama_models, store)
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
           'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'}
    server_env = {**env, 'OLLAMA_HOST': f'127.0.0.1:{args.port}', 'OLLAMA_MODELS': str(store)}
    server = None
    try:
        with (output / 'ollama.log').open('a') as log:
            server = subprocess.Popen([ollama, 'serve'], cwd=ROOT, env=server_env,
                                      stdout=log, stderr=subprocess.STDOUT, preexec_fn=parent_death_signal)
            deadline = time.monotonic() + 300
            while True:
                if server.poll() is not None:
                    raise RuntimeError('Dedicated Ollama server exited; see ollama.log')
                try:
                    if requests.get(f'http://127.0.0.1:{args.port}/', timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError('Dedicated Ollama server did not start')
                time.sleep(1)
            url = f'http://127.0.0.1:{args.port}/api/chat'
            records = generate_chunks(chunks, output / 'chunks',
                                      lambda prompt: ask_model(prompt, model=MODEL, url=url, timeout=900))
        dataset = output / 'reflections.jsonl'
        tmp = dataset.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records))
        os.replace(tmp, dataset)
        print(f'[Memory] Dataset complete: {len(records)} pairs from {len(chunks)} chunks.', flush=True)
        server.terminate()
        server.wait(timeout=30)
        server = None
        memory = output / 'memory'
        if memory.exists():
            raise FileExistsError('Memory destination exists; inspect before resuming training')
        subprocess.run([sys.executable, '-u', '-m', 'pokemon_rag.memo_train', '--dataset', str(dataset),
                        '--base-model', str(base), '--output', str(memory), '--epochs', str(args.epochs),
                        '--device', 'cuda', '--dtype', 'bfloat16'], cwd=ROOT, env=env,
                       check=True, preexec_fn=parent_death_signal)
        subprocess.run([sys.executable, '-u', '-m', 'pokemon_rag.compare_knowledge', '--memory-model', str(memory),
                        '--memory-device', 'cuda', '--output', str(output / 'comparison.json')],
                       cwd=ROOT, env=env, check=True, preexec_fn=parent_death_signal)
        write_json(output / 'complete.json', {'examples': len(records), 'chunks': len(chunks),
                   'memory': str(memory), 'comparison': str(output / 'comparison.json'),
                   'correctness': 'manual review required'})
        print('[Memory] Preparation complete. Review comparison before using the checkpoint.', flush=True)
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
