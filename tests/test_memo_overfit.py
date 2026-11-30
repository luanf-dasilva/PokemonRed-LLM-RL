import unittest

from pokemon_rag.memo_overfit import questions


class OverfitProtocolTests(unittest.TestCase):
    def test_training_questions_and_other_categories_are_separate(self):
        facts = [{'id': f'F{i}', 'question': f'Question {i}?', 'paraphrase': f'Paraphrase {i}?',
                  'answer': f'Answer {i}.', 'source_ids': ['source']} for i in range(16)]
        unseen = [{'id': 'U1', 'question': 'Unknown?', 'reference_answer': 'Cannot know.',
                   'kind': 'unanswerable', 'source_ids': []}]
        old = [{'id': 'Q1', 'query': 'Old question?'}]
        rows = questions(facts, unseen, old)
        self.assertEqual(len(rows), 34)
        self.assertEqual(sum(row['category'] == 'exact_training_question' for row in rows), 16)
        facts[0]['paraphrase'] = facts[1]['question']
        with self.assertRaisesRegex(ValueError, 'separate'):
            questions(facts, unseen, old)


if __name__ == '__main__':
    unittest.main()
