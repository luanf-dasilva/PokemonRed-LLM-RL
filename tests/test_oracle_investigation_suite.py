import json
import tempfile
import unittest
from pathlib import Path

from pokemon_game.oracle_investigation_suite_v2 import validate_eval
from pokemon_game.oracle_navigation_v2 import digest
from pokemon_game.train_oracle_investigation_v2 import validate_checkpoint


class OracleSuiteTests(unittest.TestCase):
    def test_evaluation_rejects_duplicate_missing_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dataset=root/'dataset';dataset.mkdir();checkpoint=root/'model.zip';checkpoint.write_bytes(b'model')
            (dataset/'manifest.json').write_text(json.dumps({'goals':{'center':41,'mart':42,'pallet':0}}))
            protocol={'evaluation':{'states':['heldout-08'],'horizon':120,'stochastic_seeds':[0]}}
            episodes=[{'state_id':'heldout-08','mode':mode,'seed':0,'goal':goal}
                      for mode in ('deterministic','stochastic') for goal in (None,'center','mart','pallet')]
            report={'checkpoint_sha256':digest(checkpoint),'dataset_manifest_sha256':digest(dataset/'manifest.json'),
                    'horizon':120,'initial_observations_identical_across_goals':True,'episodes':episodes}
            path=root/'evaluation';path.mkdir();(path/'summary.json').write_text(json.dumps(report))
            validate_eval(path,checkpoint,dataset,protocol)
            report['episodes'][-1]=report['episodes'][0]
            (path/'summary.json').write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,'Incompatible'):validate_eval(path,checkpoint,dataset,protocol)

    def test_incomplete_and_mismatched_checkpoints_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);(path/'manifest.json').write_text(json.dumps({'version':'oracle-checkpoint-v1',
                'identity':'a','timesteps':16384,'files':{}}))
            with self.assertRaisesRegex(ValueError,'Incomplete'):validate_checkpoint(path,'a')
            with self.assertRaisesRegex(ValueError,'identity'):validate_checkpoint(path,'other')


if __name__=='__main__':unittest.main()
