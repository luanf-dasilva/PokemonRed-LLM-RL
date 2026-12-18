import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pokemon_rag.memo_prepare import generate_chunks


class PreparationTests(unittest.TestCase):
    def test_resume_reuses_only_finished_chunks_and_rejects_changed_corpus(self):
        chunks = [{'id': 'a'}, {'id': 'b'}]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / '0000.json').write_text(json.dumps({'id': 'a', 'records': [
                {'question': 'Q', 'answer': 'A'}]}))
            with patch('pokemon_rag.memo_prepare.synthesize', return_value=[
                    {'question': 'Q', 'answer': 'A'}, {'question': 'Other', 'answer': 'B'}]) as synth:
                result = generate_chunks(chunks, root, lambda _: None)
            self.assertEqual(len(result), 2)
            self.assertEqual(synth.call_count, 1)
            self.assertEqual(json.loads((root / '0001.json').read_text())['id'], 'b')
            with self.assertRaisesRegex(ValueError, 'does not match'):
                generate_chunks([{'id': 'changed'}, chunks[1]], root, lambda _: None)


if __name__ == '__main__':
    unittest.main()
