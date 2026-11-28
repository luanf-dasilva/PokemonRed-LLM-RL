import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import torch

from pokemon_game.demonstrations.teacher_training import TeacherDistiller


class TinyPolicy(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor(logits, dtype=torch.float32))

    def set_training_mode(self, mode): self.train(mode)

    def get_distribution(self, observations):
        logits = self.logits.expand(len(observations['state']), -1)
        return SimpleNamespace(distribution=torch.distributions.Categorical(logits=logits))

    def evaluate_actions(self, observations, labels):
        distribution = self.get_distribution(observations).distribution
        return None, distribution.log_prob(labels), None


class FakeBuffer:
    def get(self, batch_size):
        for _ in range(2):
            yield SimpleNamespace(observations={'state': torch.zeros((batch_size, 1))})


class TeacherTrainingTests(unittest.TestCase):
    def test_teacher_imitation_occurs_after_interval_and_updates_only_student(self):
        space = gym.spaces.Dict({'state': gym.spaces.Box(low=0, high=1, shape=(1,))})
        teacher = SimpleNamespace(policy=TinyPolicy([0, 4]), observation_space=space, action_space=gym.spaces.Discrete(2))
        student = SimpleNamespace(policy=TinyPolicy([4, 0]), observation_space=space,
                                  action_space=gym.spaces.Discrete(2), num_timesteps=100)
        with tempfile.TemporaryDirectory() as directory:
            distiller = TeacherDistiller(teacher, student, Path(directory), interval=2, samples=6,
                                         batch_size=4, learning_rate=0.1)
            before = student.policy.logits.detach().clone()
            teacher_before = teacher.policy.logits.detach().clone()
            self.assertIsNone(distiller.after_ppo_update(FakeBuffer()))
            record = distiller.after_ppo_update(FakeBuffer())
            self.assertEqual(record['samples'], 6)
            self.assertEqual(record['teacher_action_counts'], [0, 6])
            self.assertLess(student.policy.logits[0].item(), before[0].item())
            self.assertGreater(student.policy.logits[1].item(), before[1].item())
            self.assertTrue(torch.equal(teacher.policy.logits, teacher_before))
            self.assertTrue((Path(directory) / 'teacher_updates.jsonl').exists())

    def test_mismatched_action_space_is_rejected(self):
        space = gym.spaces.Dict({'state': gym.spaces.Box(low=0, high=1, shape=(1,))})
        teacher = SimpleNamespace(policy=TinyPolicy([0, 4]), observation_space=space, action_space=gym.spaces.Discrete(2))
        student = SimpleNamespace(policy=TinyPolicy([0, 4]), observation_space=space, action_space=gym.spaces.Discrete(3))
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            TeacherDistiller(teacher, student, Path(directory))

    def test_agreement_measures_the_same_full_sample_before_and_after(self):
        space = gym.spaces.Dict({'state': gym.spaces.Box(low=0, high=1, shape=(1,))})
        teacher = SimpleNamespace(policy=TinyPolicy([0, 4]), observation_space=space, action_space=gym.spaces.Discrete(2))
        student = SimpleNamespace(policy=TinyPolicy([0.1, 0]), observation_space=space,
                                  action_space=gym.spaces.Discrete(2), num_timesteps=100)
        with tempfile.TemporaryDirectory() as directory:
            distiller = TeacherDistiller(teacher, student, directory, interval=1, samples=8,
                                         batch_size=4, learning_rate=0.5)
            record = distiller.after_ppo_update(FakeBuffer())
            self.assertEqual(record['agreement_before'], 0.0)
            self.assertEqual(record['agreement_after'], 1.0)
            path = Path(directory) / 'checkpoint.teacher.pt'
            distiller.save_state(path, 'teacher-hash')
            state = torch.load(path, weights_only=True)
            self.assertEqual((state['teacher_sha256'], state['rollouts'], state['updates']), ('teacher-hash', 1, 1))
            self.assertTrue(state['optimizer']['state'])


if __name__ == '__main__':
    unittest.main()
