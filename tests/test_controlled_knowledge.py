import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pokemon_rag.controlled_knowledge import check_cases, sha, summarize, trial
from pokemon_rag.memo import UntunedMemoryModel


class ControlledKnowledgeTests(unittest.TestCase):
    def test_memory_models_get_identical_questions_and_unverified_ids(self):
        case = {'id': 'one', 'state': {'location': 'Pallet Town'}, 'objective': 'Badge',
                'questions': ['Question one?', 'Question two?']}
        executive = Mock()
        executive.generate.return_value = {'schema_valid': True, 'goal': None}
        untuned, trained = Mock(), Mock()
        untuned.answer.side_effect = ['u1', 'u2']
        trained.answer.side_effect = ['t1', 't2']
        a = trial(case, 'untuned_memory', executive, None, untuned, trained)
        b = trial(case, 'trained_memory', executive, None, untuned, trained)
        self.assertEqual([x.args[0] for x in untuned.answer.call_args_list], case['questions'])
        self.assertEqual([x.args[0] for x in trained.answer.call_args_list], case['questions'])
        self.assertEqual([x['id'] for x in a['documents']], ['memory_1', 'memory_2'])
        self.assertFalse(a['source_grounding_verified'])
        self.assertFalse(b['source_grounding_verified'])
        self.assertEqual(executive.generate.call_args.kwargs['context_kind'], 'memory')

    def test_cases_require_pinned_independent_review(self):
        case = {'id': 'one', 'state': {'location': 'Pallet'}, 'objective': 'Badge', 'questions': ['Why?']}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'cases.json'
            path.write_text(json.dumps([case]))
            review = {'independently_reviewed': True, 'training_overlap_checked': True,
                      'reviewer': 'reviewer', 'cases_sha256': sha(path)}
            check_cases([case], review, path)
            with self.assertRaisesRegex(ValueError, 'overlap'):
                check_cases([case], {**review, 'training_overlap_checked': False}, path)
            with self.assertRaisesRegex(ValueError, 'unique IDs'):
                check_cases([case, case], review, path)

    @patch('transformers.AutoModelForCausalLM.from_pretrained')
    @patch('transformers.AutoTokenizer.from_pretrained')
    def test_untuned_control_is_explicit_and_refuses_trained_manifest(self, tokenizer, model):
        model.return_value.to.return_value = model.return_value
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            base = UntunedMemoryModel(path)
            self.assertEqual(base.manifest['format'], 'untuned-local-base')
            model.assert_called_once_with(path, local_files_only=True)
            tokenizer.assert_called_once_with(path, local_files_only=True)
            (path / 'memo_manifest.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'cannot load'):
                UntunedMemoryModel(path)

    def test_errors_and_abstentions_remain_in_denominator(self):
        rows = [{'case_id': 'a', 'condition': 'no_context', 'schema_valid': True,
                 'goal': {'goal_type': 'INSUFFICIENT_CONTEXT'}},
                {'case_id': 'b', 'condition': 'no_context', 'schema_valid': False, 'error': 'timeout'}]
        reviews = [{'case_id': 'a', 'condition': 'no_context', 'appropriate_abstention': True}]
        result = summarize(rows, reviews)['no_context']
        self.assertEqual((result['trials'], result['malformed'], result['abstentions']), (2, 1, 1))
        self.assertEqual(result['appropriate_abstention']['trial_denominator'], 2)

    @patch('pokemon_rag.controlled_knowledge.retrieve_context')
    def test_rag_variants_are_explicit_and_no_context_has_no_documents(self, retrieve):
        retrieve.return_value = [{'id': 'chunk_1', 'text': 'facts'}]
        case = {'id': 'one', 'state': {'location': 'Pallet'}, 'objective': 'Badge', 'questions': ['Why?']}
        executive = Mock()
        executive.generate.return_value = {'schema_valid': True}
        trial(case, 'rag_top4', executive, object(), None, None)
        self.assertEqual(retrieve.call_args.args[-1], 'top4')
        trial(case, 'rag_multi', executive, object(), None, None)
        self.assertEqual(retrieve.call_args.args[-1], 'multi')
        trial(case, 'no_context', executive, object(), None, None)
        self.assertEqual(executive.generate.call_args.args[2], [])

    @patch('pokemon_rag.controlled_knowledge.retrieve_context')
    def test_combined_arm_uses_same_top4_and_memory_answers(self, retrieve):
        retrieve.return_value = [{'id': 'chunk_1', 'section': 'Walkthrough', 'text': 'facts'}]
        case = {'id': 'one', 'state': {'location': 'Pallet'}, 'objective': 'Badge', 'questions': ['Why?']}
        executive, memory = Mock(), Mock()
        executive.generate.return_value = {'schema_valid': True}
        memory.answer.return_value = 'an answer'
        rag = trial(case, 'rag_top4', executive, object(), None, memory)
        memo = trial(case, 'trained_memory', executive, object(), None, memory)
        combined = trial(case, 'trained_memory_rag', executive, object(), None, memory)
        self.assertEqual(combined['documents'], rag['documents'] + memo['documents'])
        self.assertEqual(combined['executive_objective'], rag['executive_objective'])
        self.assertEqual(combined['fixed_questions'], memo['fixed_questions'])
        self.assertFalse(combined['source_grounding_verified'])
        self.assertEqual(executive.generate.call_args.kwargs['context_kind'], 'combined')
        self.assertEqual([c.args[-1] for c in retrieve.call_args_list], ['top4', 'top4'])

    @patch('pokemon_rag.controlled_knowledge.retrieve_context')
    def test_combined_arm_rejects_conflicting_evidence_ids(self, retrieve):
        retrieve.return_value = [{'id': 'memory_1', 'section': 'collision', 'text': 'facts'}]
        case = {'id': 'one', 'state': {'location': 'Pallet'}, 'objective': 'Badge', 'questions': ['Why?']}
        memory = Mock(); memory.answer.return_value = 'answer'
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            trial(case, 'trained_memory_rag', Mock(), object(), None, memory)

    @patch('pokemon_rag.controlled_knowledge.retrieve_context')
    def test_empty_memory_is_a_failure_not_silent_rag_only(self, retrieve):
        retrieve.return_value = [{'id': 'chunk_1', 'section': 'walkthrough', 'text': 'facts'}]
        case = {'id': 'one', 'state': {'location': 'Pallet'}, 'objective': 'Badge', 'questions': ['Why?']}
        memory = Mock(); memory.answer.return_value = '  '
        with self.assertRaisesRegex(ValueError, 'no usable answers'):
            trial(case, 'trained_memory_rag', Mock(), object(), None, memory)

    def test_heuristic_arm_uses_no_llm_or_memory(self):
        case = {'id': 'one', 'state': {'location':'Viridian City','has_starter':True,
                'has_oaks_parcel':False,'delivered_oaks_parcel':False},
                'objective':'Obtain the Boulder Badge','questions':['Why?']}
        executive, retriever, memory = Mock(), Mock(), Mock()
        result = trial(case, 'heuristic', executive, retriever, memory, memory)
        self.assertEqual(result['goal']['target'], 'VIRIDIAN_MART')
        executive.generate.assert_not_called(); retriever.retrieve.assert_not_called(); memory.answer.assert_not_called()


if __name__ == '__main__':
    unittest.main()
