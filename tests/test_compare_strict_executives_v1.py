import unittest

from pokemon_rag.compare_strict_executives_v1 import installed_models


class ModelIdentityTests(unittest.TestCase):
    def test_requires_distinct_installed_pinned_models(self):
        tags = [{'name': 'small', 'digest': 'a'}, {'name': 'large', 'digest': 'b'}]
        self.assertEqual(installed_models(tags, [('small', 'a'), ('large', 'b')]), tags)
        for requested in ([('small', 'a')], [('small', 'wrong'), ('large', 'b')],
                          [('small', 'a'), ('small', 'a')], [('small', 'a'), ('other', 'b')]):
            with self.subTest(requested=requested), self.assertRaises(ValueError):
                installed_models(tags, requested)

    def test_rejects_two_names_for_same_weights(self):
        tags = [{'name': 'one', 'digest': 'same'}, {'name': 'alias', 'digest': 'same'}]
        with self.assertRaises(ValueError):
            installed_models(tags, [('one', 'same'), ('alias', 'same')])


if __name__ == '__main__':
    unittest.main()
