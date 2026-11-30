import unittest

from pokemon_rag.audit_memo_data import audit


class AuditTests(unittest.TestCase):
    def test_duplicate_and_different_answer_counts_are_separate(self):
        chunks = [{'id': 'c1', 'section': 'test', 'text': 'A source.', 'source': 'local'}]
        rows = [
            {'question': 'Where?', 'answer': 'There.', 'stage': 'verified', 'source_ids': ['c1']},
            {'question': 'where', 'answer': 'there!', 'stage': 'entity', 'source_ids': ['c1']},
            {'question': 'Where?', 'answer': 'Here.', 'stage': 'verified', 'source_ids': ['missing']},
        ]
        summary, review = audit(rows, chunks, sample_size=3, seed=0)
        self.assertEqual(summary['exact_normalized_duplicate_rows'], 1)
        self.assertEqual(len(summary['same_question_different_answer_groups']), 1)
        self.assertEqual(summary['pronoun_or_deictic_flagged_rows'], [1, 2])
        self.assertEqual(summary['missing_source_references'], [{'index': 3, 'source_id': 'missing'}])
        self.assertEqual(len(review), 3)
        self.assertTrue(all(row['factual_accuracy'] is None for row in review))


if __name__ == '__main__':
    unittest.main()
