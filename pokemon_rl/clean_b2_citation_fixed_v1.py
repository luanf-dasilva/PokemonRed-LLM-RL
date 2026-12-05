"""Citation-corrected L2 arm sharing the clean B2-resilient initialization."""
import argparse
import json
from pathlib import Path
import shutil

from pokemon_game import clean_b2_resilient_v1 as clean
from pokemon_game import l2_recovery_50m_v1 as runner
from pokemon_game.milestone_executive_v1 import LLMOnlyFixedSelector
from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.train_oracle_investigation_v2 import hash_obj

ROOT=Path(__file__).resolve().parents[1]
PAIR=ROOT/'pokemon_game/data/clean-b2-resilient-v1-20261203'
EXTRA=('pokemon_game/clean_b2_citation_fixed_v1.py','pokemon_game/milestone_executive_v1.py',
       'pokemon_game/strict_citation_executive_v2.py')
_BASE_BROKER=runner.broker


def citation_fixed_broker(*args):
    # This executes only in the new broker process. No training job or shared
    # module is patched in another process.
    from pokemon_game import strict_goal_executive_v1 as schema
    schema.StrictGoalSelector=LLMOnlyFixedSelector
    return _BASE_BROKER(*args)


def prepare(output):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    source=PAIR/'l2_guided';protocol=json.loads((source/'protocol.json').read_text())
    if digest(source/'protocol.json')!=(source/'protocol.sha256').read_text().strip():raise ValueError('Clean pair protocol changed')
    if hash_obj(protocol['spec'])!=protocol['identity']:raise ValueError('Clean pair identity changed')
    spec=dict(protocol['spec']);hashes=dict(spec['source_sha256'])
    hashes.update({name:digest(ROOT/name) for name in EXTRA})
    spec.update({'version':'clean-b2-citation-fixed-v1','arm':'l2_citation_fixed',
                 'goal_policy':'existing L2 with empty-only citations and 20% null episodes',
                 'source_sha256':hashes,
                 'control_note':'Shares the exact clean B2 initial model and settings of the null and historical-L2 arms.'})
    for folder in ('checkpoints','sessions','source'):(output/folder).mkdir()
    for name,sha in hashes.items():
        dst=output/'source'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
        if digest(dst)!=sha:raise ValueError(f'Source changed: {name}')
    runner.atomic(output/'protocol.json',{'identity':hash_obj(spec),'spec':spec})
    (output/'protocol.sha256').write_text(digest(output/'protocol.json')+'\n')
    runner.atomic(output/'status.json',{'state':'prepared','checkpoint_step':0,'target':spec['target']})
    print(json.dumps({'prepared':str(output),'initial_model_sha256':spec['initial_model_sha256']}),flush=True)


def run(output):
    runner.broker=citation_fixed_broker
    clean.run(output)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=('prepare','run'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.command=='prepare':prepare(a.output)
    else:run(a.output)


if __name__=='__main__':main()
