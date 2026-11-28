import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from pokemon_game.goal_resolver import plan_goal
from pokemon_rag.memo import MemoPlanner
from pokemon_rag.memo_data import synthesize
from pokemon_rag.memo_train import encode_example
from pokemon_rag.planner import make_payload


class MemoTests(unittest.TestCase):
    def test_training_masks_all_prompt_tokens(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return [1, 2, 3] if len(messages) == 2 else [1, 2, 3, 4, 5]
        row = encode_example(Tokenizer(), 'question', 'answer', 5)
        self.assertEqual(row['input_ids'].tolist(), [[1, 2, 3, 4, 5]])
        self.assertEqual(row['labels'].tolist(), [[-100, -100, -100, 4, 5]])
        with self.assertRaisesRegex(ValueError, 'max-length'):
            encode_example(Tokenizer(), 'question', 'answer', 4)

    def test_synthesis_preserves_provenance_and_omits_non_gen_one(self):
        chunk = {'id': 'c1', 'section': 'Lab', 'text': 'Oak gives a starter.', 'part': 1,
                 'source': 'https://example.test', 'game': 'Pokémon Red and Blue', 'generation': 1,
                 'site': 'bulbapedia', 'scope': 'generation I walkthrough'}
        pair = {'question': 'Who gives a starter?', 'answer': 'Professor Oak.'}
        rows = synthesize([chunk, {**chunk, 'id': 'c2', 'generation': 2}], lambda prompt: [pair])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['source_ids'], ['c1'])
        self.assertEqual(rows[0]['source_urls'], ['https://example.test'])

    @patch('pokemon_rag.memo.requests.post')
    def test_multi_turn_queries_memory_and_labels_its_output_unverified(self, post):
        responses = []
        for questions in (['Where is Oak?', 'Where is Oak?'], ['What happens in Oak’s Lab?']):
            response = Mock()
            response.json.return_value = {'message': {'content': json.dumps({'questions': questions})}}
            responses.append(response)
        post.side_effect = responses
        executive = SimpleNamespace(url='http://localhost/test', timeout=1, model='exec', generate=Mock(
            return_value={'goal': {'target': 'Pallet Town'}, 'schema_valid': True}))
        memory = SimpleNamespace(answer=Mock(side_effect=['In Pallet Town.', 'Oak gives a starter.']))
        result = MemoPlanner(memory, executive).generate({'location': 'Pallet Town'}, 'Get a starter')
        self.assertEqual(memory.answer.call_count, 2)
        self.assertEqual([d['id'] for d in result['documents']], ['memory_1', 'memory_2'])
        self.assertFalse(result['source_grounding_verified'])
        self.assertEqual(executive.generate.call_args.kwargs['context_kind'], 'memory')
        self.assertIn('In Pallet Town.', post.call_args.kwargs['json']['messages'][1]['content'])

    def test_memory_context_does_not_claim_sources(self):
        payload = make_payload({'location': 'Pallet Town'}, 'Goal',
                               [{'id': 'memory_1', 'section': 'Memory', 'text': 'Answer'}],
                               context_kind='memory')
        self.assertIn('not source documents', payload['messages'][0]['content'])
        self.assertIn('UNVERIFIED MEMORY MODEL ANSWERS', payload['messages'][1]['content'])

    def test_missing_memory_never_falls_back_to_rag(self):
        with self.assertRaisesRegex(ValueError, 'requires --memory-model'):
            plan_goal({'location': 'Pallet Town'}, 'Goal', 'missing', backend='memo')
        with self.assertRaisesRegex(ValueError, 'Unknown knowledge backend'):
            plan_goal({'location': 'Pallet Town'}, 'Goal', 'missing', backend='other')

    @patch('pokemon_rag.planner.PokemonPlanner')
    @patch('pokemon_rag.retrieval_experiments.retrieve_context')
    @patch('pokemon_rag.retriever.PokemonRetriever')
    def test_rag_remains_explicitly_selectable(self, retriever, retrieve_context, planner):
        retrieve_context.return_value = [{'id': 'chunk_1'}]
        planner.return_value.generate.return_value = {'schema_valid': True}
        result = plan_goal({'location': 'Pallet Town'}, 'Goal', '/index', backend='rag')
        retriever.assert_called_once_with('/index')
        self.assertEqual(result['knowledge_backend'], 'rag')
        self.assertEqual(result['documents'], [{'id': 'chunk_1'}])
        self.assertEqual(retrieve_context.call_args.args[-1], 'multi')

    def test_train_and_reload_tiny_causal_model(self):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        from pokemon_rag.memo import MemoryModel
        from pokemon_rag import memo_train
        vocabulary = {'[UNK]': 0, '[EOS]': 1, 'user': 2, 'assistant': 3, 'system': 4,
                      'Where': 5, 'Oak': 6, 'Pallet': 7, '?': 8, '.': 9}
        backend = Tokenizer(models.WordLevel(vocabulary, unk_token='[UNK]'))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]', eos_token='[EOS]')
        tokenizer.chat_template = ("{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' }}"
                                   "{% endfor %}{% if add_generation_prompt %}{{ 'assistant ' }}{% endif %}")
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            base, output = directory / 'base', directory / 'trained'
            base.mkdir()
            tokenizer.save_pretrained(base)
            initial = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocabulary), n_positions=128,
                                                  n_embd=16, n_layer=1, n_head=2, bos_token_id=1, eos_token_id=1))
            initial.save_pretrained(base)
            data = directory / 'qa.jsonl'
            data.write_text(json.dumps({'question': 'Where Oak ?', 'answer': 'Pallet .'}) + '\n')
            args = ['memo_train', '--dataset', str(data), '--base-model', str(base), '--output', str(output),
                    '--epochs', '1', '--max-length', '128', '--learning-rate', '0.001']
            with patch('sys.argv', args):
                memo_train.main()
            memory = MemoryModel(output, max_new_tokens=3)
            self.assertEqual(memory.manifest['examples'], 1)
            self.assertFalse(torch.equal(initial.get_input_embeddings().weight,
                                         memory.model.get_input_embeddings().weight))
            self.assertIsInstance(memory.answer('Where Oak ?'), str)


if __name__ == '__main__':
    unittest.main()
