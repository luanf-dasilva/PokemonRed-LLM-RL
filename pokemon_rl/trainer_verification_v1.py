"""Conservative trainer-specific outcome verification for separate evaluation.

Identity is (map, wCurOpponent, wTrainerNo); event mappings are taken from the
pinned pret/pokered map objects and script trainer headers.  An event transition
for the matching trainer and stable surviving overworld are required for a new
verified victory. XP and defeated-opponent observations are corroboration only.
"""
import itertools

from pokemon_game.battle_handoff import party_experience
from pokemon_game.battle_recovery_handoff_v1 import (BattleRecoveryHandoff, party_health,
                                                       reconcile, recover_blackout)
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.state_encoder import EVENT_FLAGS, MAP_ID
from pokemon_game.strategic_battle_v1 import run_battle

CUR_OPPONENT, TRAINER_NO = 0xD059, 0xD05D

# Class IDs include the cartridge's 200 offset.  The event must be newly set;
# mapping only identity tuples uniquely specified by local map object scripts.
TRAINER_EVENTS = {
    (54,234,1):'EVENT_BEAT_BROCK', (54,205,1):'EVENT_BEAT_PEWTER_GYM_TRAINER_0',
    **{(33,225,num):'EVENT_BEAT_ROUTE22_RIVAL_1ST_BATTLE' for num in (4,5,6)},
    **{(14,cls,num):f'EVENT_BEAT_ROUTE_3_TRAINER_{i}' for i,(cls,num) in enumerate(
        [(202,4),(201,1),(203,1),(202,5),(203,2),(201,2),(202,6),(203,3)])},
    **{(59,cls,num):f'EVENT_BEAT_MT_MOON_1_TRAINER_{i}' for i,(cls,num) in enumerate(
        [(209,1),(201,3),(203,5),(208,1),(203,6),(202,7),(202,8)])},
    (61,208,2):'EVENT_BEAT_MT_MOON_EXIT_SUPER_NERD',
    **{(61,230,i+1):f'EVENT_BEAT_MT_MOON_3_TRAINER_{i}' for i in range(4)},
}


def event_set(memory, lookups, name):
    bit=lookups['events'][name]['id']
    return bool(memory[EVENT_FLAGS + bit//8] & (1 << (bit%8)))


def classify_trainer(evidence):
    """Require a matched new defeat flag and a stable living overworld."""
    if (evidence.get('mapped_event') and evidence.get('event_before') is False
        and evidence.get('event_after') is True and evidence.get('same_map') is True
        and evidence.get('stable_samples',0)>=2 and evidence.get('party_alive') is True
        and evidence.get('battle_flag') == 0):
        return 'verified_victory'
    return 'ended_unverified'


class TrainerEvidenceHandoff(BattleRecoveryHandoff):
    """Use the same combat policy with deferred, event-backed confirmation."""
    def __init__(self, env, lookups, **kwargs):
        super().__init__(env, record_details=True, **kwargs)
        self.lookups=lookups;self.pending=None;self.ids=itertools.count(1)

    def reset(self, **kwargs):
        self.pending=None
        return self.env.reset(**kwargs)

    def _sample_pending(self):
        if self.pending is None:return None
        p=self.pending;memory=self.unwrapped.pyboy.memory;p['sample_steps']+=1
        try:
            health=party_health(memory);xp=party_experience(memory)
        except ValueError:
            health=[];xp=[]
        flag=int(memory[BATTLE_FLAG]);same_map=int(memory[MAP_ID])==p['identity'][0]
        signature=(int(memory[MAP_ID]),tuple((x['hp'],x['max_hp']) for x in health),
                   tuple(x['experience'] for x in xp))
        if flag==0 and same_map and health and any(x['hp']>0 for x in health):
            p['stable_samples']=p['stable_samples']+1 if signature==p.get('last_signature') else 1
            p['last_signature']=signature
        else:p['stable_samples']=0;p['last_signature']=None
        p['battle_flag']=flag;p['same_map']=same_map;p['party_alive']=bool(health) and any(x['hp']>0 for x in health)
        if p['mapped_event']:
            p['event_after']=event_set(memory,self.lookups,p['mapped_event'])
        classification=classify_trainer(p)
        if classification=='verified_victory' or p['sample_steps']>=128 or not same_map or flag in (1,2,255):
            result={k:v for k,v in p.items() if k!='last_signature'}
            result['classification']=classification;self.pending=None;return result
        return None

    def step(self, action):
        obs,reward,terminated,truncated,info=self.env.step(action)
        base=self.unwrapped; memory=base.pyboy.memory;flag=int(memory[BATTLE_FLAG]);info=dict(info)
        resolution=self._sample_pending()
        if resolution:info['trainer_verification']=resolution
        if terminated or truncated or flag==0:
            return obs,reward,terminated,truncated,info
        if flag not in (1,2):
            info['battle_handoff']={'outcome':'unsupported_battle_state','battle_flag':flag}
            return obs,reward,False,True,info
        identity=(int(memory[MAP_ID]),int(memory[CUR_OPPONENT]),int(memory[TRAINER_NO])) if flag==2 else None
        event=TRAINER_EVENTS.get(identity)
        before=event_set(memory,self.lookups,event) if event else None
        result=run_battle(base.pyboy,None,'C1',self.knowledge,self.max_decisions,self.frame_limit,1)
        reward+=reconcile(base);recovery=None;outcome=result['outcome']
        if outcome=='defeat':
            try:recovery=recover_blackout(base.pyboy,max_frames=self.recovery_frames)
            except ValueError as exc:recovery={'outcome':'unsupported_defeat_state','error':str(exc),'frames':0}
            if recovery['outcome']=='recovered':reward+=reconcile(base);outcome='defeat_recovered'
        obs=base._get_obs()
        xp=[{'experience_gained':row['experience_gained']} for row in result['decisions']
            if row.get('experience_gained') is not None and row['experience_gained']>0]
        battle_id=next(self.ids)
        # Reclassify trainer exits uniformly; existing outcome may use a less
        # specific historical event heuristic, so don't inherit that verdict.
        if flag==2 and outcome in ('verified_victory','ended_unverified'):
            outcome='ended_unverified'
            self.pending={'battle_id':battle_id,'identity':list(identity),'mapped_event':event,
                'event_before':before,'event_after':None,'sample_steps':0,'stable_samples':0,
                'experience_gained':sum(x['experience_gained'] for x in xp),
                'opponent_progression':result['opponents_defeated_with_xp_evidence'],
                'initial_opponent':result['initial']['opponent'], 'final_opponent':result['final']['opponent']}
        info['battle_handoff']={'id':battle_id,'outcome':outcome,'mode':result['mode'],
            'identity':list(identity) if identity else None,'mapped_event':event,'event_before':before,
            'frames':result['actual_frames']+(recovery or {}).get('frames',0),
            'battle_frames':result['actual_frames'],'decisions':len(result['decisions']),
            'verified_victory':outcome=='verified_victory','recovery':recovery,'experience_events':xp,
            'opponent_progression':result['opponents_defeated_with_xp_evidence']}
        truncated=outcome not in ('defeat_recovered','verified_victory','ended_unverified')
        return obs,reward,False,truncated,info
