"""Run the existing B-matrix trainer while saving its exact initial policy.

This instrumentation changes checkpoint output only, not PPO/environment settings.
"""
from pokemon_game import curriculum_experiment as base


class InitialCaptureRecorder(base.Recorder):
    def _on_training_start(self):
        self.model.save(str(self.output / 'initial_model.zip'))
        super()._on_training_start()


def main():
    base.Recorder = InitialCaptureRecorder
    base.main()


if __name__ == '__main__': main()
