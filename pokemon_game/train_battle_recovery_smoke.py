"""Isolated bounded PPO integration check for the opt-in battle wrapper."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from pokemon_game.battle_recovery_handoff_v1 import BattleRecoveryHandoff
from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.train_trainer_handoff_smoke import NullGoal

ROOT = Path(__file__).resolve().parents[1]


class Recorder(BaseCallback):
    def __init__(self, output, initial):
        super().__init__(); self.output, self.initial = output, initial; self.counts = Counter()
    def _on_step(self):
        for info, done in zip(self.locals['infos'], self.locals['dones']):
            self.counts['episode_ends'] += int(done)
            if info.get('persistent_world', {}).get('saved'):
                self.counts['persistent_world_saves'] += 1
            battle = info.get('battle_handoff')
            if battle:
                self.counts[f"{battle['mode']}_{battle['outcome']}"] += 1
                detail = info.get('battle_detail', {})
                with (self.output/'battles.jsonl').open('a') as f:
                    f.write(json.dumps({'transition': self.num_timesteps-self.initial, **battle,
                        'party_before': detail.get('initial', {}).get('party_experience'),
                        'party_after_battle': detail.get('final', {}).get('party_experience')})+'\n')
                if battle['mode'] == 'trainer':
                    with (self.output/'trainer-details.jsonl').open('a') as f:
                        f.write(json.dumps({'transition':self.num_timesteps-self.initial, **detail}, allow_nan=False)+'\n')
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--capture', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--steps', type=int, default=512)
    p.add_argument('--episode-steps', type=int, default=5000)
    p.add_argument('--persistent-world', action='store_true')
    p.add_argument('--capture-trainers', action='store_true')
    args = p.parse_args()
    if args.steps < 512 or args.steps % 512 or args.episode_steps < 2:
        p.error('steps must be a positive multiple of 512')
    checkpoint = args.checkpoint.resolve(strict=True)
    manifest = json.loads((checkpoint.parent/'manifest.json').read_text())
    if digest(checkpoint) != manifest['files']['model.zip']:
        raise ValueError('Checkpoint hash mismatch')
    capture = args.capture.resolve(strict=True)
    captured = json.loads((capture/'capture.json').read_text())
    snapshot = capture/'before-action.state'
    if digest(snapshot) != captured['snapshots'][snapshot.name] or digest(ROOT/'PokemonRed.gb') != captured['rom_sha256']:
        raise ValueError('Snapshot or ROM checksum mismatch')
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    sessions = output/'sessions'; sessions.mkdir()
    source = ('pokemon_game/train_battle_recovery_smoke.py','pokemon_game/battle_recovery_handoff_v1.py',
              'pokemon_game/strategic_battle_v1.py','pokemon_game/experimental_trainer_battle.py',
              'pokemon_game/battle_env.py','v2/red_gym_env_v2.py')
    if args.persistent_world:
        source += ('pokemon_game/persistent_world_v1.py','pokemon_game/adaptive_curriculum.py',
                   'pokemon_game/l_guidance_runner_v2.py')
    protocol = {'version': 'battle-recovery-ppo-smoke-v1', 'source_sha256': {n:digest(ROOT/n) for n in source},
                'checkpoint_sha256': digest(checkpoint), 'checkpoint_step': manifest['timesteps'],
                'snapshot_sha256': digest(snapshot), 'rom_sha256': captured['rom_sha256'],
                'seed': 0, 'device': args.device, 'additional_transitions': args.steps, 'workers': 1,
                'episode_steps':args.episode_steps, 'persistent_world':args.persistent_world,
                'capture_trainers':args.capture_trainers,
                'goal': 'null', 'limitations': ['One fixed start and a short PPO integration check.',
                    'No executive calls, no independent battle win-rate or goal-conditioning claim.',
                    'Prior PPO state loaded with fresh emulator episodes; original run untouched.']}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    sys.path.insert(0,str(ROOT/'v2')); os.chdir(ROOT/'v2'); torch.set_num_threads(1)
    from red_gym_env_v2 import RedGymEnv
    config = {'headless':True,'save_final_state':False,'early_stop':False,'action_freq':24,
              'init_state':str(snapshot),'max_steps':args.episode_steps,'print_rewards':False,'save_video':False,
              'fast_video':True,'session_path':sessions,'gb_path':str(ROOT/'PokemonRed.gb'),
              'debug':False,'reward_scale':.5,'explore_weight':.25,
              'rewards':{'level':True,'opponent_level':True,'death_penalty':True}}
    def create():
        base=RedGymEnv(config);base.pyboy.set_emulation_speed(0)
        battle=BattleRecoveryHandoff(base,capture_dir=output/'trainer-captures' if args.capture_trainers else None)
        if args.persistent_world:
            from pokemon_game.adaptive_curriculum import AdaptiveStarts
            from pokemon_game.persistent_world_v1 import PersistentWorldStarts
            data=SimpleNamespace(root=capture,states={'train':{'id':'trainer-start','split':'train',
                                                               'file':'before-action.state'}})
            battle=PersistentWorldStarts(AdaptiveStarts(battle,snapshot,output/'archive','initial'),data,0,output)
        return NullGoal(battle)
    env=DummyVecEnv([create]);started=time.monotonic()
    try:
        model=PPO.load(str(checkpoint),env=env,device=args.device)
        if model.num_timesteps != manifest['timesteps'] or model.n_envs != 1:
            raise ValueError('Unexpected checkpoint or worker count')
        model.set_random_seed(0);baseline=model.num_timesteps;model.verbose=1
        recorder=Recorder(output,baseline)
        model.learn(total_timesteps=args.steps,callback=recorder,reset_num_timesteps=False)
        model.save(str(output/'model.zip'))
        result={'status':'complete','additional_transitions':model.num_timesteps-baseline,
                'counts':dict(recorder.counts),'elapsed_seconds':time.monotonic()-started,
                'model_sha256':digest(output/'model.zip')}
        (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
    except BaseException as exc:
        (output/'failure.json').write_text(json.dumps({'error':f'{type(exc).__name__}: {exc}'},indent=2)+'\n')
        raise
    finally:env.close()


if __name__ == '__main__':main()
