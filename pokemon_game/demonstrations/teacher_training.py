"""Periodic PPO distillation from a fixed policy on learner-visited states."""
import json
import math
import os
from pathlib import Path

import torch
from stable_baselines3 import PPO


def validate_policy_spaces(teacher, student):
    if teacher.observation_space != student.observation_space or teacher.action_space != student.action_space:
        raise ValueError('Teacher and learner observation/action spaces differ')


class TeacherDistiller:
    """Imitate deterministic teacher actions on the last completed PPO rollout."""
    def __init__(self, teacher, student, output, *, interval=5, samples=2048,
                 batch_size=512, learning_rate=3e-5):
        if interval < 1 or samples < 1 or batch_size < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError('Invalid teacher imitation parameters')
        validate_policy_spaces(teacher, student)
        self.teacher, self.student, self.output = teacher, student, Path(output)
        self.interval, self.samples, self.batch_size = interval, samples, batch_size
        self.optimizer = torch.optim.Adam(student.policy.parameters(), lr=learning_rate)
        self.updates, self.rollouts = 0, 0
        self.teacher.policy.set_training_mode(False)
        self.teacher.policy.requires_grad_(False)

    def after_ppo_update(self, rollout_buffer):
        self.rollouts += 1
        if self.rollouts % self.interval:
            return None
        self.student.policy.set_training_mode(False)
        count = 0
        total_loss = 0.0
        action_counts = [0] * self.student.action_space.n
        samples = []
        for batch in rollout_buffer.get(self.batch_size):
            remaining = self.samples - count
            if remaining <= 0:
                break
            observations = {key: value[:remaining] for key, value in batch.observations.items()}
            with torch.no_grad():
                labels = self.teacher.policy.get_distribution(observations).distribution.probs.argmax(dim=-1)
            size = int(labels.numel())
            count += size
            samples.append((observations, labels))
            for label in labels.tolist():
                action_counts[int(label)] += 1
        if not count:
            raise ValueError('The PPO rollout had no observations for teacher imitation')

        def agreement():
            with torch.no_grad():
                correct = sum(int((self.student.policy.get_distribution(observations).distribution.probs.argmax(dim=-1)
                                   == labels).sum()) for observations, labels in samples)
            return correct / count

        agreement_before = agreement()
        self.student.policy.set_training_mode(True)
        for observations, labels in samples:
            _, log_prob, _ = self.student.policy.evaluate_actions(observations, labels)
            loss = -log_prob.mean()
            if not torch.isfinite(loss):
                raise ValueError('Non-finite teacher imitation loss')
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.student.policy.parameters(), 0.5)
            self.optimizer.step()
            size = int(labels.numel())
            total_loss += float(loss.detach()) * size
        self.student.policy.set_training_mode(False)
        agreement_after = agreement()
        self.updates += 1
        record = {'rollout': self.rollouts, 'timesteps': self.student.num_timesteps,
                  'samples': count, 'teacher_action_counts': action_counts,
                  'agreement_before': agreement_before, 'agreement_after': agreement_after,
                  'mean_loss': total_loss / count}
        with (self.output / 'teacher_updates.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        print(f"[Teacher] PPO step {record['timesteps']:,}: {count:,} learner states; "
              f"agreement {record['agreement_before']:.1%} -> {record['agreement_after']:.1%}; "
              f"loss {record['mean_loss']:.4f}.", flush=True)
        return record

    def save_state(self, path, teacher_sha256):
        """Save guidance state alongside a policy checkpoint, not a full training snapshot."""
        path = Path(path)
        temporary = path.with_name(path.name + '.tmp')
        torch.save({'version': 1, 'teacher_sha256': teacher_sha256, 'rollouts': self.rollouts,
                    'updates': self.updates, 'student_timesteps': self.student.num_timesteps,
                    'interval': self.interval, 'samples': self.samples, 'batch_size': self.batch_size,
                    'optimizer': self.optimizer.state_dict()}, temporary)
        os.replace(temporary, path)


class TeacherGuidedPPO(PPO):
    """Keep imitation after PPO.train and before collecting the next rollout."""
    def _excluded_save_params(self):
        return super()._excluded_save_params() + ['teacher_distiller']

    def train(self):
        super().train()
        if getattr(self, 'teacher_distiller', None) is not None:
            self.teacher_distiller.after_ppo_update(self.rollout_buffer)
