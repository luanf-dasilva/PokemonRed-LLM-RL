"""Create a provenance manifest for the B2 guidance foundation; never launch jobs."""
import argparse
import json
from pathlib import Path

from pokemon_game.experiment_suite_5m import sha, verify_source, verify_spec
from pokemon_game.resumable_ppo_5m import validate_checkpoint

TARGET = 5_001_216
SOURCE_FILES = ('pokemon_game/curriculum_experiment.py', 'pokemon_game/battle_handoff.py',
                'pokemon_game/battle_env.py', 'pokemon_game/adaptive_curriculum.py',
                'v2/red_gym_env_v2.py', 'v2/global_map.py', 'v2/events.json', 'v2/map_data.json',
                'PokemonRed.gb', 'pokemon_game/data/cache-benchmark-20261127/pallet-post-starter.state')


def freeze(root):
    root=Path(root).resolve(strict=True)
    registry=json.loads((root/'registry.json').read_text())
    verify_source(root,registry)
    reference=None;checkpoints=[]
    for seed in range(3):
        name=f'B2-seed-{seed}';item=registry['runs'][name];spec_path=root/'specs'/f'{name}.json'
        if item['state']!='completed' or item['timesteps']!=TARGET:
            raise ValueError(f'{name} has not completed the 5M target')
        verify_spec(spec_path,item);spec=json.loads(spec_path.read_text())
        common={key:value for key,value in spec.items() if key not in ('run_id','seed','identity_sha256')}
        if reference is not None and common!=reference:raise ValueError('B2 specifications differ by more than seed')
        reference=common
        if (spec['condition']!='B2' or spec['curriculum']!='control' or not spec['battle_handoff']
                or spec['reward_package'] or spec['teacher_initialization'] or spec['teacher_distillation']
                or spec['spatial_condition']):
            raise ValueError('The selected experiment is not the requested B2 foundation')
        path=root/'runs'/name/'checkpoints'/f'step-{TARGET:09d}'
        manifest=validate_checkpoint(path,spec)
        if manifest['timesteps']!=TARGET:raise ValueError('Checkpoint transition mismatch')
        checkpoints.append({'run_id':name,'seed':seed,'spec_path':str(spec_path),'spec_sha256':sha(spec_path),
            'checkpoint':str(path),'manifest_sha256':sha(path/'manifest.json'),
            'model_sha256':manifest['files']['model.zip'],'last_checkpoint_device':manifest.get('execution_device','cpu (legacy manifest)')})
    return {'version':'llm-b2-foundation-v1','suite':str(root),'configuration':reference,
        'source_root':str(root/'source'),
        'source_sha256':{name:registry['source_sha256'][name] for name in SOURCE_FILES},
        'historical_checkpoints':checkpoints,
        'purpose':'Unconditioned B2 controls and oracle diagnostics; goal-conditioned PPO requires a new observation architecture.',
        'hardware_note':'Historical 5M runs include CPU and CUDA segments; consult suite scheduling history.',
        'limitations':['Wild battle controller handles supported encounters only.',
            'B2 uses no adaptive curriculum, new reward package, teacher initialization, imitation or spatial novelty.',
            'No potential-based shaping is enabled in the B2 foundation.']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(); result=freeze(args.suite)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(f'Wrote {args.output}; no jobs launched')


if __name__=='__main__':main()
