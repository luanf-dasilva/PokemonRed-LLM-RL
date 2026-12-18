"""Instrument a frozen upstream bundle to save initial/post-update policies."""
import argparse
import importlib.util
from pathlib import Path
from stable_baselines3 import PPO


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--interval',type=int,default=102400)
    args=parser.parse_args()
    if args.interval < 1: parser.error('interval must be positive')
    bundle=args.bundle.resolve(strict=True)
    spec=importlib.util.spec_from_file_location('frozen_upstream_launcher',bundle/'launcher.py')
    launcher=importlib.util.module_from_spec(spec); spec.loader.exec_module(launcher)
    learn, train = PPO.learn, PPO.train
    def capture_initial(self,*a,**kw):
        self.save(str(bundle/'run/initial_model.zip'))
        return learn(self,*a,**kw)
    def capture_update(self,*a,**kw):
        result=train(self,*a,**kw)
        if self.num_timesteps and self.num_timesteps % args.interval == 0:
            self.save(str(bundle/f'run/ppo-post-update-{self.num_timesteps:09}.zip'))
        return result
    PPO.learn, PPO.train = capture_initial, capture_update
    try: launcher.run(bundle)
    finally: PPO.learn, PPO.train = learn, train


if __name__=='__main__': main()
