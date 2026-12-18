import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from pokemon_rag.knowledge.generate_qa import facts, generate, sections
from pokemon_rag.knowledge.html_tables import extract_tables
from pokemon_rag.knowledge.hybrid import HybridRetriever
from pokemon_rag.knowledge.pret_pokered import extract, red_lines
from pokemon_rag.knowledge.pokeapi import extract as extract_pokeapi
from pokemon_rag.knowledge.relationships import KnowledgeStore
from pokemon_rag.knowledge.validate import validate_qa, validate_records
from pokemon_rag.memo_train import load_examples
from pokemon_rag.retrieval_experiments import generation_one_verified


ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / 'pokemon_rag/data/pret-pokered-full-1982c0c7'


class CanonicalTests(unittest.TestCase):
    def test_red_conditional_rejects_unknown_and_excludes_blue(self):
        self.assertEqual(list(red_lines('db common\nIF DEF(_RED)\ndb red\nENDC\nIF DEF(_BLUE)\ndb blue\nENDC')),
                         ['db common', 'db red'])
        with self.assertRaisesRegex(ValueError, 'Unsupported conditional'):
            list(red_lines('IF DEF(_YELLOW)\ndb unknown\nENDC'))
        with self.assertRaisesRegex(ValueError, 'Unclosed'):
            list(red_lines('IF DEF(_RED)\ndb red'))

    def test_tables_retain_row_and_column_spans_without_assuming_version(self):
        html = ('<div class="mw-parser-output"><h2>Pokémon encounters</h2><table>'
                '<tr><th rowspan="2">Area</th><th colspan="2">Version</th></tr>'
                '<tr><td>Red</td><td>Blue</td></tr></table></div>')
        table = extract_tables(html, 'https://example.test', 1, '42', 'a' * 64)[0]
        self.assertEqual(table['rows'][0][0]['rowspan'], 2)
        self.assertEqual(table['rows'][0][1]['colspan'], 2)
        self.assertEqual(table['version'], 'unverified')

    def test_pokeapi_includes_only_explicit_red_blue_level_up(self):
        def move(name, version, method, level):
            return {'move': {'name': name}, 'version_group_details': [{'version_group': {'name': version},
                'move_learn_method': {'name': method}, 'level_learned_at': level}]}
        payload = {'id': 1, 'name': 'bulbasaur', 'is_default': True,
                   'game_indices': [{'version': {'name': 'red'}}],
                   'stats': [{'base_stat': 999}], 'moves': [move('vine-whip', 'red-blue', 'level-up', 13),
                       move('modern-only', 'sword-shield', 'level-up', 1), move('tm-only', 'red-blue', 'machine', 0)]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pokemon.json'
            path.write_text(json.dumps(payload))
            record = extract_pokeapi(path)
            self.assertEqual(record['attributes']['level_up'], [{'level': 13, 'move': 'vine-whip'}])
            self.assertNotIn('stats', record['attributes'])
            self.assertTrue(generation_one_verified(sections([record])[0]))
            payload['game_indices'] = [{'version': {'name': 'yellow'}}]
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, 'no Red game index'):
                extract_pokeapi(path)

    def test_entity_links_and_evidence_stay_separate_from_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'canonical.jsonl'
            rows = [{'id': 'trainer', 'entity': 'Brock party 1', 'category': 'trainer_party',
                     'attributes': {'trainer_class': 'Brock'},
                     'relations': [{'target': 'species:geodude'}]},
                    {'id': 'species:geodude', 'entity': 'Geodude', 'category': 'species',
                     'attributes': {}, 'relations': [{'target': 'type:rock'}]},
                    {'id': 'move', 'entity': 'Water Gun', 'category': 'move', 'attributes': {},
                     'relations': [{'target': 'type:rock'}]}]
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            store = KnowledgeStore(path)
            self.assertEqual(store.find('brock')[0]['id'], 'trainer')
            self.assertEqual({r['id'] for r in store.related('trainer', depth=3)}, {'species:geodude', 'move'})

    def test_hybrid_combines_dense_and_lexical_and_honors_filter(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        metadata = {'site': 'pret', 'scope': 'pinned pret Gen I Red disassembly', 'version': 'red',
                    'generation': 1, 'game': 'Pokémon Red and Blue', 'source': 'https://example.test',
                    'source_revision': '123'}
        docs = [{**metadata, 'id': 'first', 'record_id': 'r1', 'section': 'Brock', 'text': 'Geodude Onix'},
                {**metadata, 'id': 'second', 'record_id': 'r2', 'section': 'Squirtle', 'text': 'Water type'}]
        dense = SimpleNamespace(chunks=docs, retrieve=Mock(side_effect=lambda q, k, predicate: [d for d in docs[::-1] if predicate(d)]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'canonical.jsonl'
            path.write_text(''.join(json.dumps({'id': f'r{i}', 'entity': str(i), 'category': 'species',
                                                'attributes': {}, 'relations': []}) + '\n' for i in (1, 2)))
            hybrid = HybridRetriever(dense, path)
            results = hybrid.retrieve('Brock Geodude', k=2)
            self.assertEqual(results[0]['id'], 'first')
            self.assertEqual(hybrid.retrieve('Brock', predicate=lambda d: d['id'] == 'second')[0]['id'], 'second')
            with self.assertRaises(ValueError):
                hybrid.retrieve(' ', k=1)

    @unittest.skipUnless(SNAPSHOT.exists(), 'Pinned pret/pokered snapshot is not available')
    def test_actual_snapshot_version_scoping_and_deterministic_answers(self):
        records, _ = extract(SNAPSHOT)
        by_id = {r['id']: r for r in records}
        self.assertEqual(Counter(r['category'] for r in records)['species'], 151)
        self.assertEqual(Counter(r['category'] for r in records)['move'], 165)
        brock = by_id['pret:trainer_party:Brock:1']
        self.assertEqual(brock['attributes']['party'], [{'level': 12, 'species': 'GEODUDE'},
                                                        {'level': 14, 'species': 'ONIX'}])
        self.assertEqual(by_id['pret:move:VINE_WHIP']['attributes']['base_power_byte'], 35)
        self.assertEqual(by_id['pret:type_matchup:GHOST:PSYCHIC_TYPE']['attributes']['multiplier'], 0.0)
        route = by_id['pret:wild_encounter:Route22:grass']['attributes']['slots']
        self.assertEqual(route[1]['species'], 'NIDORAN_M')  # Blue has Nidoran F in this slot.
        self.assertEqual(sum(s['weight_out_of_256'] for s in route), 256)
        self.assertEqual(by_id['pret:map:VIRIDIAN_CITY:north:ROUTE_2']['attributes']['direction'], 'north')
        qa = generate(records)
        validate_records(records)
        validate_qa(qa, records)
        self.assertEqual(qa, generate(records))
        self.assertTrue(any('level 12 Geodude, level 14 Onix' in r['answer'] for r in qa))
        self.assertTrue(all(generation_one_verified(doc) for doc in sections(records)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'qa.jsonl'
            path.write_text(''.join(json.dumps(r) + '\n' for r in qa))
            self.assertEqual(len(load_examples(path)), len(qa))


if __name__ == '__main__':
    unittest.main()
