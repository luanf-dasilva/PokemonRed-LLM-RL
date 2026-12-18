import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch

from pokemon_rag.knowledge.fp32_diagnostic import OffloadedAdamW


class PrecisionDiagnosticTests(unittest.TestCase):
    def test_offloaded_adam_matches_float32_cpu_adam(self):
        original = torch.optim.AdamW
        OffloadedAdamW.original_optimizer = original
        reference = torch.nn.Parameter(torch.tensor([0.5, -1.25], dtype=torch.float32))
        candidate = torch.nn.Parameter(reference.detach().clone())
        expected = original([reference], lr=0.01, foreach=False)
        actual = OffloadedAdamW([candidate], lr=0.01)
        for gradient in ([0.2, -0.4], [-0.1, 0.3]):
            expected.zero_grad(set_to_none=True)
            actual.zero_grad(set_to_none=True)
            reference.grad = torch.tensor(gradient)
            candidate.grad = torch.tensor(gradient)
            expected.step()
            actual.step()
            self.assertTrue(torch.allclose(reference, candidate, atol=1e-7, rtol=0))
        self.assertEqual(actual.state[candidate]['exp_avg'].dtype, torch.float32)
        self.assertEqual(actual.state[candidate]['exp_avg_sq'].dtype, torch.float32)

    def test_requested_epoch_checkpoints_share_one_training_trajectory(self):
        from pokemon_rag import memo_train
        import transformers

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return [1, 2] if len(messages) == 2 else [1, 2, 3]
            def save_pretrained(self, path):
                (Path(path) / 'tokenizer.txt').write_text('tokenizer')

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.0))
            def forward(self, **batch):
                return SimpleNamespace(loss=self.weight.square())
            def save_pretrained(self, path):
                (Path(path) / 'weight.txt').write_text(str(float(self.weight.detach())))

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data, output = tmp / 'data.jsonl', tmp / 'output'
            data.write_text(json.dumps({'question': 'Q?', 'answer': 'A.'}) + '\n')
            args = ['memo_train', '--dataset', str(data), '--base-model', 'fake', '--output', str(output),
                    '--epochs', '2', '--learning-rate', '0.1', '--save-epochs', '1', '2']
            with patch('sys.argv', args), patch.object(transformers.AutoTokenizer, 'from_pretrained', return_value=Tokenizer()), \
                    patch.object(transformers.AutoModelForCausalLM, 'from_pretrained', return_value=Model()):
                memo_train.main()
            one = json.loads((output / 'epoch-01/memo_manifest.json').read_text())
            two = json.loads((output / 'epoch-02/memo_manifest.json').read_text())
            self.assertEqual((one['epochs'], two['epochs']), (1, 2))
            self.assertEqual(one['dataset_sha256'], two['dataset_sha256'])
            self.assertNotEqual((output / 'epoch-01/weight.txt').read_text(),
                                (output / 'epoch-02/weight.txt').read_text())


if __name__ == '__main__':
    unittest.main()
