import json
import tempfile
import unittest
from pathlib import Path

from pokemon_rag.knowledge.benchmark import check
from pokemon_rag.knowledge.audit_corpus import audit
from pokemon_rag.knowledge.freeze import freeze
from pokemon_rag.knowledge.generate_qa import generate, sections
from pokemon_rag.knowledge.warps import parse_warps


ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT = ROOT / 'pokemon_rag/data/pret-pokered-full-1982c0c7'
CORPUS = ROOT / 'pokemon_rag/data/canonical-red-v1'


class KnowledgeQualityTests(unittest.TestCase):
    @unittest.skipUnless(CORPUS.exists(), 'Frozen corpus not available')
    def test_regeneration_stable_after_json_sorting(self):
        records = [json.loads(line) for line in (CORPUS / 'canonical.jsonl').read_text().splitlines()]
        qa = [json.loads(line) for line in (CORPUS / 'reflections.jsonl').read_text().splitlines()]
        self.assertEqual(generate(records), qa)
        self.assertEqual(sections(records), json.loads((CORPUS / 'sections.json').read_text()))

    @unittest.skipUnless(CORPUS.exists() and SNAPSHOT.exists(), 'Frozen corpus or source not available')
    def test_freeze_detects_later_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'copy'
            manifest = freeze(CORPUS, output)
            self.assertEqual(manifest['qa_examples'], 3104)
            with (output / 'reflections.jsonl').open('a') as stream:
                stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                audit(output, SNAPSHOT)

    @unittest.skipUnless(SNAPSHOT.exists(), 'Pinned source not available')
    def test_static_and_dynamic_warps_are_separate_and_accurate(self):
        rows = parse_warps(SNAPSHOT)
        self.assertEqual(len(rows), 805)
        self.assertEqual(sum(r['classification'] == 'source_defined_destination' for r in rows), 559)
        self.assertEqual(sum(r['classification'] == 'dynamic_last_map' for r in rows), 244)
        center = next(r for r in rows if r['id'] == 'pret:warp:VIRIDIAN_CITY:1')
        self.assertEqual((center['x'], center['y'], center['destination_map']), (23, 25, 'VIRIDIAN_POKECENTER'))
        self.assertEqual(center['destination_coordinates'], {'x': 3, 'y': 7})
        unresolved = [r for r in rows if r['classification'] == 'unresolved_destination_index']
        self.assertEqual(len(unresolved), 2)
        copied = next(r for r in rows if r['id'] == 'pret:warp:UNDERGROUND_PATH_ROUTE_7_COPY:3')
        self.assertEqual(copied['destination_map'], 'UNDERGROUND_PATH_WEST_EAST')

    @unittest.skipUnless(CORPUS.exists(), 'Frozen corpus not available')
    def test_benchmark_sources_and_question_disjointness(self):
        records = [json.loads(line) for line in (CORPUS / 'canonical.jsonl').read_text().splitlines()]
        qa = [json.loads(line) for line in (CORPUS / 'reflections.jsonl').read_text().splitlines()]
        benchmark = json.loads((ROOT / 'research/pokered/knowledge-benchmark-draft-v1.json').read_text())
        self.assertEqual(check(benchmark, records, qa)['cases'], 40)
        bad = {'cases': [dict(benchmark['cases'][0], question=qa[0]['question'])]}
        with self.assertRaisesRegex(ValueError, 'exactly matches training'):
            check(bad, records, qa)
        bad = {'cases': [dict(benchmark['cases'][0], sources=['not-a-record'])]}
        with self.assertRaisesRegex(ValueError, 'source record'):
            check(bad, records, qa)

    @unittest.skipUnless(CORPUS.exists(), 'Frozen corpus not available')
    def test_draft_relational_sources_exist_and_benchmark_is_not_copied(self):
        records = [json.loads(line) for line in (CORPUS / 'canonical.jsonl').read_text().splitlines()]
        ids = {row['id'] for row in records}
        training = json.loads((ROOT / 'research/pokered/early-relational-qa-draft.json').read_text())['examples']
        benchmark = json.loads((ROOT / 'research/pokered/knowledge-benchmark-draft-v1.json').read_text())['cases']
        self.assertTrue(all(ref in ids for row in training for ref in row['sources']))
        self.assertFalse({row['question'].casefold() for row in training} &
                         {row['question'].casefold() for row in benchmark})
        self.assertTrue(all(row['review_status'] == 'pending' for row in training))


if __name__ == '__main__':
    unittest.main()
