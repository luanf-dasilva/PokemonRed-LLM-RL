"""Small real-emulator CPU/heap benchmark; no PPO model or training job."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc

ROOT = Path(__file__).resolve().parent.parent
ACTIONS = [1,1,1,3,3,3,3,3,2,3,3,3,3,3,3,3]


def case(name, episodes):
    sys.path.insert(0, str(ROOT/'v2')); os.chdir(ROOT/'v2')
    from red_gym_env_v2 import RedGymEnv
    from pokemon_game.spatial_exploration_v4 import PersistentSpatialReward
    with tempfile.TemporaryDirectory() as tmp:
        config = {'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
          'init_state':str(ROOT/'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state'),
          'max_steps':100,'print_rewards':False,'save_video':False,'fast_video':True,
          'session_path':Path(tmp)/'sessions','gb_path':str(ROOT/'PokemonRed.gb'),'debug':False,
          'reward_scale':.5,'explore_weight':0,'rewards':{}}
        base = RedGymEnv(config); base.pyboy.set_emulation_speed(0)
        env = PersistentSpatialReward(base) if name == 'spatial' else base
        tracemalloc.start()
        start_cpu, start_wall = time.process_time(), time.perf_counter()
        try:
            for _ in range(episodes):
                env.reset()
                for action in ACTIONS: env.step(action)
            cpu, wall = time.process_time()-start_cpu, time.perf_counter()-start_wall
            current, peak = tracemalloc.get_traced_memory()
            memory_bytes = len(json.dumps(env.export_worker_memory())) if name == 'spatial' else 0
            return {'case':name,'episodes':episodes,'transitions':episodes*len(ACTIONS),
                    'cpu_seconds':cpu,'wall_seconds':wall,'cpu_ms_per_transition':cpu*1000/(episodes*len(ACTIONS)),
                    'python_traced_current_bytes':current,'python_traced_peak_bytes':peak,
                    'process_max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    'serialized_worker_memory_bytes':memory_bytes}
        finally:
            base.pyboy.stop(save=False); tracemalloc.stop()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=('baseline','spatial'))
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--output', type=Path)
    args=p.parse_args()
    if args.episodes < 1: p.error('episodes must be positive')
    if args.case:
        print(json.dumps(case(args.case,args.episodes)))
    else:
        if args.output is None: p.error('--output is required')
        results=[]
        for name in ('baseline','spatial'):
            r=subprocess.run([sys.executable,'-m','pokemon_game.benchmark_spatial_reward','--case',name,'--episodes',str(args.episodes)],
                cwd=ROOT,text=True,capture_output=True,check=True)
            results.append(json.loads(r.stdout.splitlines()[-1]))
        value={'results':results,'limits':'Sequential single-worker CPU benchmark; same short action sequence, no battles, no PPO, tracemalloc enabled. RSS is whole-process peak; not a 32-worker projection.'}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as f: json.dump(value,f,indent=2); f.write('\n')
        print(json.dumps(value,indent=2))


if __name__=='__main__': main()
