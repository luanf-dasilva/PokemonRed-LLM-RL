"""Smoke-test and run the isolated concurrent CUDA teacher–student experiment."""
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
SOURCE = BUNDLE / 'source'
SUPERVISOR = Path('/home/lderahdo/sys-adm/monitors/amonitor/thermal_supervisor.py')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def status(stage, **fields):
    path = BUNDLE / 'status.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps({'stage':stage,'updated_unix':time.time(),**fields},indent=2)+'\n')
    os.replace(temp,path)


def validate(plan):
    if sha(BUNDLE/'adapter.py')!=plan['adapter_sha256'] or sha(BUNDLE/'supervise_run.py')!=plan['queue_sha256']:
        raise ValueError('Frozen adapter or queue hash mismatch')
    for name, expected in plan['source_sha256'].items():
        if sha(SOURCE/name)!=expected:
            raise ValueError(f'Source hash mismatch: {name}')
    for name,path in {'rom':SOURCE/'PokemonRed.gb','teacher':SOURCE/'v2/runs/poke_125829120_steps.zip',
                      'lookups':SOURCE/'pokemon_rag/data/pret-pokered/processed/lookups.json'}.items():
        if sha(path)!=plan['inputs'][name]: raise ValueError(f'Input hash mismatch: {name}')
    for path,expected in plan['inputs']['states'].items():
        if sha(SOURCE/path)!=expected: raise ValueError(f'Save hash mismatch: {path}')
    if sys.version!=plan['python']:
        raise ValueError('Python version changed')
    for name,expected in plan['dependencies'].items():
        if importlib.metadata.version(name)!=expected: raise ValueError(f'Dependency changed: {name}')


def resources():
    memory={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'): memory['available_ram_kib']=int(line.split()[1])
    result=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],
                          text=True,capture_output=True,timeout=10,check=True)
    memory['available_vram_mib']=int(result.stdout.strip().splitlines()[0])
    memory['available_disk_bytes']=shutil.disk_usage(BUNDLE).free
    if memory.get('available_ram_kib',0)<12*1024*1024: raise RuntimeError(f'Insufficient available RAM: {memory}')
    if memory['available_vram_mib']<2048: raise RuntimeError(f'Insufficient free VRAM: {memory}')
    if memory['available_disk_bytes']<20*1024**3: raise RuntimeError(f'Insufficient free disk: {memory}')
    return memory


def args_for(output,smoke):
    return [sys.executable,'-u',str(BUNDLE/'adapter.py'),'--output',str(output),
        '--condition','adaptive','--battle-handoff','--reward-features',
        '--teacher-checkpoint',str(SOURCE/'v2/runs/poke_125829120_steps.zip'), '--teacher-initialize',
        '--teacher-interval',str(1 if smoke else 5),'--teacher-samples','2048','--teacher-batch-size','512',
        '--teacher-learning-rate','0.00003','--checkpoint-every',str(1 if smoke else 50),
        '--start-state',str(SOURCE/'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state'),
        '--eval-state',str(SOURCE/'init.state'),'--eval-state',str(SOURCE/'has_pokedex.state'),
        '--rom',str(SOURCE/'PokemonRed.gb'),'--seed','0','--workers','8','--n-steps','512','--batch-size','512',
        '--rollouts',str(4 if smoke else 12208),'--max-steps','300','--eval-every',str(1 if smoke else 25),
        '--scorecard-manifest',str(SOURCE/'research/controlled_experiments/states-v1.json'),
        '--scorecard-max-steps',str(16 if smoke else 300),'--scorecard-common']


def smoke_result(output):
    complete=json.loads((output/'complete.json').read_text())
    protocol=json.loads((output/'protocol.json').read_text())
    updates=[json.loads(line) for line in (output/'teacher_updates.jsonl').read_text().splitlines()]
    diagnostics=[json.loads(line) for line in (output/'ppo_diagnostics.jsonl').read_text().splitlines()]
    cards=[json.loads(line) for line in (output/'scorecard.jsonl').read_text().splitlines()]
    if complete['timesteps']!=16384 or protocol['total_timesteps']!=16384:
        raise ValueError('Incorrect smoke transition count')
    if not updates or not diagnostics or any(not row['device'].startswith('cuda') for row in diagnostics):
        raise ValueError('Teacher updates or CUDA PPO diagnostics are missing')
    if any(row['samples']<=0 for row in updates): raise ValueError('Empty imitation update')
    if len(cards)!=30 or {x['evaluation_mode'] for x in cards}!={'native','common'} or any(x.get('error') for x in cards):
        raise ValueError('Fixed-start smoke scorecards incomplete or failed')
    if not (output/'final_model.zip').is_file() or not (output/'final_model.teacher.pt').is_file():
        raise ValueError('Final smoke policy or teacher optimizer is missing')
    return {'transitions':complete['timesteps'],'teacher_updates':len(updates),
            'ppo_updates':len(diagnostics),'scorecard_rows':len(cards),
            'device':diagnostics[-1]['device'],'max_reserved_vram_bytes':max(x['gpu_reserved_bytes'] for x in diagnostics)}


def execute(stage,smoke):
    output=BUNDLE/stage
    if output.exists(): raise FileExistsError(output)
    command=['taskset','-c','24-27',sys.executable,str(SUPERVISOR),'--log',str(BUNDLE/f'{stage}-thermal.jsonl'),
             '--cpus','4','--hot','85','--cool','80','--stable-seconds','30','--on-seconds','1',
             '--off-seconds','4','--temperature-only','--',*args_for(output,smoke)]
    status('waiting_for_thermal_gate_'+stage, command=command)
    with (BUNDLE/f'{stage}.log').open('w') as log:
        return subprocess.call(command,cwd=SOURCE,stdout=log,stderr=subprocess.STDOUT)


def main():
    if (BUNDLE/'status.json').exists(): raise FileExistsError('Queue already started')
    try:
        plan=json.loads((BUNDLE/'experiment.json').read_text())
        validate(plan)
        initial=resources()
        status('preflight_complete',resources=initial,label=plan['label'])
        code=execute('smoke',True)
        if code: raise RuntimeError(f'Smoke process exited {code}')
        smoke=smoke_result(BUNDLE/'smoke')
        validate(plan)
        after=resources()
        status('smoke_passed',smoke=smoke,resources=after)
        code=execute('train',False)
        if code or not (BUNDLE/'train/complete.json').is_file():
            raise RuntimeError(f'Training did not complete: exit {code}')
        complete=json.loads((BUNDLE/'train/complete.json').read_text())
        if complete.get('timesteps')!=plan['actual_transitions']:
            raise ValueError('Final transition count mismatch')
        status('complete',smoke=smoke,result=complete)
        return 0
    except Exception as error:
        status('failed',error=f'{type(error).__name__}: {error}')
        print(f'{type(error).__name__}: {error}',flush=True)
        return 1


if __name__=='__main__':
    raise SystemExit(main())
