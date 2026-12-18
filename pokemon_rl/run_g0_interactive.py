"""Watch a completed G0 checkpoint in the suite's pinned upstream environment."""
import argparse
import json
import os
from pathlib import Path
import sys
import uuid

from stable_baselines3 import PPO

from pokemon_game.experiments import _verify_b
from pokemon_game.experiment_suite_5m import verify_source, verify_spec
from pokemon_game.resumable_ppo_5m import validate_checkpoint

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',type=Path,default=ROOT/'pokemon_game/data/controlled-5m-20261130')
    p.add_argument('--seed',type=int,choices=(0,1,2),default=0)
    p.add_argument('--start-state',type=Path,default=ROOT/'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state')
    p.add_argument('--speed',type=int,default=3,help='Display speed multiplier; 0 is unlimited')
    p.add_argument('--deterministic',action='store_true')
    args=p.parse_args()
    if args.speed<0:p.error('speed must not be negative')
    suite=args.suite.resolve(strict=True);start=args.start_state.resolve(strict=True)
    data=json.loads((suite/'registry.json').read_text())
    experiment=_verify_b(suite) if (suite/'experiment.json').is_file() else None
    if experiment is None:
        verify_source(suite,data)
    name=f'G0-seed-{args.seed}';item=data['runs'][name];spec_path=suite/'specs'/f'{name}.json'
    if item['state']!='completed':raise ValueError(f'{name} has not completed training')
    if experiment is not None and experiment['run_id'] != name:
        raise ValueError(f'Experiment does not contain {name}')
    verify_spec(spec_path,experiment if experiment is not None else item);spec=json.loads(spec_path.read_text())
    checkpoint=suite/'runs'/name/'checkpoints'/f"step-{item['target']:09d}"
    validate_checkpoint(checkpoint,spec)
    source=suite/'source';upstream=source/'upstream-v2'
    sys.path.insert(0,str(upstream));os.chdir(upstream)
    from red_gym_env_v2 import RedGymEnv
    session=ROOT/'pokemon_game/data'/f'g0-viewer-{uuid.uuid4().hex[:8]}'
    config={'headless':False,'save_final_state':False,'early_stop':False,'action_freq':24,
        'init_state':str(start),'max_steps':spec['max_episode_steps'],'print_rewards':False,
        'save_video':False,'fast_video':True,'session_path':session,'gb_path':str(source/'PokemonRed.gb'),
        'debug':False,'reward_scale':0.5,'explore_weight':0.25}
    env=RedGymEnv(config);env.pyboy.set_emulation_speed(args.speed)
    try:
        model=PPO.load(str(checkpoint/'model.zip'),device='cpu')
        obs,_=env.reset(seed=args.seed)
        print(f'Watching {name}; upstream environment; start={start}; speed={args.speed}x',flush=True)
        print('No separate battle controller. Close the window or interrupt the process to stop.',flush=True)
        while True:
            action,_=model.predict(obs,deterministic=args.deterministic)
            obs,_,terminated,truncated,_=env.step(int(action))
            if terminated or truncated:
                print(f'Viewer episode ended at {env.step_count} actions.',flush=True)
                break
    finally:env.pyboy.stop(save=False)


if __name__=='__main__':main()
