"""Small real-CUDA teacher/student test with synthetic observations, not a training run."""
import importlib.util
import json
from pathlib import Path
import tempfile
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT=Path(__file__).resolve().parents[2]
BUNDLE=ROOT/'pokemon_game/data/teacher-student-50m-gpu-concurrent-20261130'
spec=importlib.util.spec_from_file_location('concurrent_cuda_preflight',BUNDLE/'adapter.py')
adapter=importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
torch.set_num_threads(1)
with tempfile.TemporaryDirectory(prefix='teacher-cuda-preflight-') as directory:
 output=Path(directory)
 adapter.configure(output)
 teacher=adapter.experiment.PPO.load(str(BUNDLE/'source/v2/runs/poke_125829120_steps.zip'),device='cpu')
 class Dummy(gym.Env):
  def __init__(self):
   self.observation_space=teacher.observation_space
   self.action_space=teacher.action_space
  def obs(self):
   return {name:np.zeros(space.shape,dtype=space.dtype) for name,space in self.observation_space.spaces.items()}
  def reset(self,*,seed=None,options=None): return self.obs(),{}
  def step(self,action): return self.obs(),0.0,False,False,{}
 env=DummyVecEnv([Dummy])
 student=adapter.teacher_training.TeacherGuidedPPO('MultiInputPolicy',env,n_steps=8,batch_size=8,n_epochs=1,
                                                  seed=0,device='cpu')
 adapter.teacher_training.validate_policy_spaces(teacher,student)
 student.policy.load_state_dict(teacher.policy.state_dict(),strict=True)
 student.teacher_distiller=adapter.teacher_training.TeacherDistiller(teacher,student,output,interval=1,
                                                                     samples=8,batch_size=8,learning_rate=3e-5)
 student.learn(total_timesteps=16)
 diagnostics=[json.loads(line) for line in (output/'ppo_diagnostics.jsonl').read_text().splitlines()]
 updates=[json.loads(line) for line in (output/'teacher_updates.jsonl').read_text().splitlines()]
 assert teacher.device.type=='cuda' and student.device.type=='cuda'
 assert len(diagnostics)==2 and len(updates)==2 and all(row['samples']==8 for row in updates)
 print('GPU preflight passed:',json.dumps({'gpu':torch.cuda.get_device_name(0),'teacher_device':str(teacher.device),
       'student_device':str(student.device),'ppo_updates':len(diagnostics),'imitation_updates':len(updates),
       'diagnostic_keys':sorted(diagnostics[-1])}),flush=True)
 env.close()
