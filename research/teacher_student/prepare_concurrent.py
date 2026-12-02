"""Freeze the exploratory concurrent CUDA teacher–student experiment."""
import hashlib
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path('/tmp/pokemon-controlled-d2f2df0')
BUNDLE = ROOT / 'pokemon_game/data/teacher-student-50m-gpu-concurrent-20261130'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare():
    plan = json.loads((ROOT / 'pokemon_game/data/controlled-screen-plan-20261130.json').read_text())
    if BUNDLE.exists():
        raise FileExistsError(BUNDLE)
    for name, expected in plan['controlled_source_sha256'].items():
        if sha(ARCHIVE / name) != expected:
            raise ValueError(f'Archive source hash mismatch: {name}')
    for name, path in {'rom_sha256': ROOT / 'PokemonRed.gb',
                       'teacher_sha256': ROOT / 'v2/runs/poke_125829120_steps.zip',
                       'lookup_sha256': ROOT / 'pokemon_rag/data/pret-pokered/processed/lookups.json'}.items():
        if sha(path) != plan[name]:
            raise ValueError(f'Input hash mismatch: {name}')
    states = json.loads((ROOT / 'research/controlled_experiments/states-v1.json').read_text())
    for state in states['states']:
        if sha(ROOT / state['path']) != state['sha256']:
            raise ValueError(f"Save hash mismatch: {state['id']}")
    BUNDLE.mkdir(parents=True)
    shutil.copytree(ARCHIVE, BUNDLE / 'source', symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(ROOT / 'research/teacher_student/concurrent_cuda.py', BUNDLE / 'adapter.py')
    shutil.copy2(ROOT / 'research/teacher_student/run_concurrent.py', BUNDLE / 'supervise_run.py')
    record = {'version':'concurrent-teacher-cuda-v1', 'source_commit':plan['candidate_commit'],
              'source_sha256':plan['controlled_source_sha256'], 'inputs':{'rom':plan['rom_sha256'],
              'teacher':plan['teacher_sha256'], 'lookups':plan['lookup_sha256'],
              'states':{state['path']:state['sha256'] for state in states['states']}},
              'adapter_sha256':sha(BUNDLE / 'adapter.py'), 'queue_sha256':sha(BUNDLE / 'supervise_run.py'),
              'python':sys.version,'dependencies':{name:importlib.metadata.version(name) for name in
                  ('stable-baselines3','gymnasium','pyboy','torch','numpy')},
              'requested_transitions':50000000,'actual_transitions':50003968,
              'workers':8,'n_steps':512,'rollouts':12208,'batch_size':512,'seed':0,'device':'cuda',
              'teacher':{'checkpoint':'v2/runs/poke_125829120_steps.zip', 'initialize':True,
                         'imitation_interval_rollouts':5,'samples':2048,'batch_size':512,'learning_rate':0.00003},
              'curriculum':'adaptive','battle_handoff':'wild only','reward_features':True,
              'cpu_affinity':[24,25,26,27], 'thermal':{'hot_c':85,'cool_c':80,'stable_seconds':30,
                         'on_seconds':1,'off_seconds':4},
              'label':'Exploratory concurrent teacher-student run; not controlled B6 evidence.',
              'limitations':['Runs concurrently with the original PPO baseline; throughput and wall time share resources.',
                  'CUDA device and launcher differ from the approved CPU B6 matrix; not an exact controlled condition.',
                  'Adaptive starts, wild-battle handoff, reward package, teacher initialization and imitation are bundled.',
                  'Trainer battles remain unsupported; battle ended is not necessarily victory.']}
    (BUNDLE/'experiment.json').write_text(json.dumps(record,indent=2)+'\n')
    print(f'Prepared {BUNDLE}; no training launched.')


if __name__ == '__main__':
    prepare()
