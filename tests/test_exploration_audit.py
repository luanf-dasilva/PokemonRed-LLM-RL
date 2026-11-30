import json
import tempfile
import unittest
from pathlib import Path

from pokemon_game.exploration_audit import inspect_run


class ExplorationAuditTests(unittest.TestCase):
    def test_counts_episode_sources_and_uses_last_cumulative_counter(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'complete.json').write_text('{"timesteps": 10}')
            episodes = [{'start_role': 'worst', 'start_source': 'worst', 'episode_steps': 2,
                         'original_return': 3, 'truncated': True, 'start_state': {'map_id': 0},
                         'state': {'map_id': 1}, 'progress': {'raw_event_flags_gained': 1, 'badge_delta': 0}},
                        {'start_role': 'initial', 'start_source': 'initial', 'episode_steps': 4,
                         'original_return': 1, 'truncated': True, 'start_state': {'map_id': 0},
                         'state': {'map_id': 0}, 'progress': {'raw_event_flags_gained': 0, 'badge_delta': 0}}]
            (path / 'episodes.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in episodes))
            rows = [{'rollout': 1, 'reward_component_totals': {'novelty': 2}},
                    {'rollout': 2, 'reward_component_totals': {'novelty': 3}}]
            (path / 'training.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            result = inspect_run(path)
            self.assertEqual(result['episode_start_roles'], {'worst': 1, 'initial': 1})
            self.assertEqual(result['mean_episode_steps_by_start_role']['worst'], 2)
            self.assertEqual(result['last_rollout']['reward_component_totals']['novelty'], 3)
            self.assertEqual(result['raw_event_bits_gained_sum'], 1)


if __name__ == '__main__':
    unittest.main()
