import json
import multiprocessing as mp
from pathlib import Path
from queue import Queue
import tempfile
import unittest

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv
from pokemon_game.l_guidance_runner_v2 import BrokerSelector, SafeExecutive, SampledStarts, heuristic_selector
from test_executive_goals import FakeGame, flags, state


class TinyDataset:
    def __init__(self):
        self.root=Path('/tmp');self.states={str(i):{'id':str(i),'split':'train','file':f'{i}.state'} for i in range(3)}
        self.states['held']={'id':'held','split':'heldout','file':'held.state'}


def dummy_broker(requests,responses):
    request=requests.get(timeout=20)
    responses.put({'request_id':request['request_id'],'goal':{'kind':'reach_map','map_id':42}})


class QueueEnv(gym.Env):
    def __init__(self,requests,responses):
        self.action_space=spaces.Discrete(2);self.observation_space=spaces.Box(0,1,(1,),dtype=np.float32)
        self.selector=BrokerSelector(requests,responses,0,10)
    def reset(self,**kwargs):return np.zeros(1,dtype=np.float32),{}
    def step(self,action):
        try:goal=self.selector({},'test');info={'goal':goal}
        except Exception as exc:info={'error':repr(exc)}
        return np.zeros(1,dtype=np.float32),0.0,False,False,info


class RunnerTests(unittest.TestCase):
    def test_rejected_plan_uses_logged_explicit_null(self):
        def reject(s,reason):raise ValueError('unsupported event')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.jsonl'
            env=SafeExecutive(FakeGame(),flags(),reject,state_reader=state,trace_path=path)
            _,info=env.reset();record=info['executive']
            self.assertTrue(record['rejected']);self.assertEqual(record['fallback'],'explicit_null_goal')
            self.assertEqual(record['goal'],{'kind':'null'})
            self.assertIn('unsupported event',json.loads(path.read_text())['error'])

    def test_l0_never_invents_goal_and_preserves_reward(self):
        env=SafeExecutive(FakeGame(),flags(),None,state_reader=state)
        _,info=env.reset();self.assertEqual(info['executive']['goal'],{'kind':'null'})
        self.assertEqual(env.step(0)[1],2.5)

    def test_sampled_null_episode_does_not_call_guidance(self):
        base=FakeGame();base.null_episode=True;calls=[]
        env=SafeExecutive(base,flags(),lambda s,r:calls.append(r),state_reader=state)
        _,info=env.reset();self.assertEqual(calls,[])
        self.assertTrue(info['executive']['sampled_null_episode'])
        self.assertEqual(info['executive']['goal'],{'kind':'null'})

    def test_heuristic_uses_canonical_executable_map(self):
        select=heuristic_selector({'maps':{'VIRIDIAN_MART':{'id':42}}})
        s={'map_id':1,'location':'Viridian City','has_starter':True,'has_oaks_parcel':False,
           'delivered_oaks_parcel':False,'badges':0,'hp_fraction':.8,'completed_events':['EVENT_GOT_STARTER']}
        self.assertEqual(select(s,'episode_start'),{'kind':'reach_map','map_id':42})

    def test_worker_sampler_resumes_and_never_selects_heldout(self):
        a=SampledStarts(FakeGame(),TinyDataset(),0);b=SampledStarts(FakeGame(),TinyDataset(),0)
        a.reset(seed=4);snapshot=a.export_sampler();b.restore_sampler(snapshot)
        for _ in range(10):
            first=a.reset()[1]['guidance_start'];second=b.reset()[1]['guidance_start']
            self.assertEqual(first,second);self.assertNotEqual(first,'held')

    def test_broker_discards_stale_reply(self):
        request,response=Queue(),Queue();response.put({'request_id':0,'goal':{'kind':'event'}})
        response.put({'request_id':1,'goal':{'kind':'reach_map','map_id':42}})
        selector=BrokerSelector(request,response,0,1)
        self.assertEqual(selector({},'test'),{'kind':'reach_map','map_id':42})
        self.assertEqual(request.get()['request_id'],1)

    def test_forkserver_workers_can_share_broker_queues(self):
        ctx=mp.get_context('forkserver');manager=ctx.Manager();self.addCleanup(manager.shutdown)
        request=manager.Queue();response=manager.Queue()
        broker=ctx.Process(target=dummy_broker,args=(request,response));broker.start()
        env=SubprocVecEnv([lambda:QueueEnv(request,response)],start_method='forkserver')
        try:
            env.reset();_,_,_,info=env.step(np.array([0]))
            self.assertNotIn('error',info[0]);self.assertEqual(info[0]['goal'],{'kind':'reach_map','map_id':42})
        finally:
            try:env.close()
            finally:broker.join(timeout=10)
            if broker.is_alive():broker.terminate();broker.join()
        self.assertEqual(broker.exitcode,0)


if __name__=='__main__':unittest.main()
