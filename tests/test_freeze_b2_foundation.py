import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pokemon_game.freeze_b2_foundation import SOURCE_FILES, TARGET, freeze


class FreezeB2Tests(unittest.TestCase):
    def test_requires_completed_matched_b2_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'specs').mkdir()
            registry={'runs':{},'source_sha256':{name:'digest' for name in SOURCE_FILES}}
            for seed in range(3):
                name=f'B2-seed-{seed}'
                registry['runs'][name]={'state':'completed','timesteps':TARGET}
                spec={'run_id':name,'seed':seed,'identity_sha256':str(seed),
                      'condition':'B2','curriculum':'control','battle_handoff':True,
                      'reward_package':False,'teacher_initialization':False,
                      'teacher_distillation':False,'spatial_condition':False}
                (root/'specs'/f'{name}.json').write_text(json.dumps(spec))
            (root/'registry.json').write_text(json.dumps(registry))
            with patch('pokemon_game.freeze_b2_foundation.verify_source'), \
                 patch('pokemon_game.freeze_b2_foundation.verify_spec'), \
                 patch('pokemon_game.freeze_b2_foundation.validate_checkpoint',
                       return_value={'timesteps':TARGET,'files':{'model.zip':'model-hash'}}), \
                 patch('pokemon_game.freeze_b2_foundation.sha',return_value='digest'):
                result=freeze(root)
                self.assertEqual(len(result['historical_checkpoints']),3)
                path=root/'specs/B2-seed-1.json';changed=json.loads(path.read_text())
                changed['teacher_initialization']=True;path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError,'specifications differ'):
                    freeze(root)


if __name__=='__main__':unittest.main()
