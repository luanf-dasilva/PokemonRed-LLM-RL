"""Isolated Gen-I battle experiments; never modifies the frozen battle driver.

C0 first legal move, C1 conservative expected damage, C2/C3 simulator search.
Simulations use a second PyBoy and inherit the exact internal game RNG state.
"""
from collections import Counter
from io import BytesIO
import hashlib
import math
from pathlib import Path
import re
import time

from pokemon_game.battle_env import (BattleAction, BATTLE_TYPE, DISABLED_MOVE, ENEMY,
    MENU_ITEM, MENU_X, MENU_Y, PLAYER, TILEMAP, _encoded, mon)
from pokemon_game.battle_handoff import party_experience
from pokemon_game.emulator_simulator import BATTLE_FLAG
from pokemon_game.experimental_trainer_battle import TrainerController
from pokemon_game.state_encoder import EVENT_FLAGS, MAP_ID, PARTY_COUNT

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'pokemon_rag/data/pret-pokered-full-1982c0c7'


def snapshot(pyboy):
    stream = BytesIO(); pyboy.save_state(stream); return stream.getvalue()


def sha(data): return hashlib.sha256(data).hexdigest()


def event(memory, index):
    return bool(memory[EVENT_FLAGS + index // 8] & (1 << (index % 8)))


class Knowledge:
    """Read pinned disassembly move order, Gen-I types and matchup table."""
    def __init__(self, root=SOURCE):
        root = Path(root)
        paths = ('data/moves/moves.asm', 'constants/move_constants.asm',
                 'constants/type_constants.asm', 'data/types/type_matchups.asm')
        self.source_sha256 = {p: sha((root / p).read_bytes()) for p in paths}
        move_lines = (root / paths[0]).read_text().splitlines()
        rows = []
        for line in move_lines:
            m = re.fullmatch(r'\s*move\s+([A-Z0-9_]+)\s*,\s*([A-Z0-9_]+)\s*,\s*(\d+)\s*,\s*([A-Z0-9_]+)\s*,\s*(\d+)\s*,\s*(\d+)\s*', line)
            if m:
                name, effect, power, typ, accuracy, pp = m.groups()
                rows.append({'name':name, 'effect':effect, 'power':int(power), 'type':typ,
                             'accuracy':int(accuracy), 'pp':int(pp)})
        ids = re.findall(r'^\s*const\s+([A-Z0-9_]+)', (root/paths[1]).read_text(), re.M)
        if len(rows) != 165 or ids[0] != 'NO_MOVE' or ids[1:166] != [x['name'] for x in rows]:
            raise ValueError('Move table and move IDs do not match')
        self.moves = {i: row for i, row in enumerate(rows, 1)}
        self.types = {}; value = 0
        for line in (root / paths[2]).read_text().splitlines():
            next_match = re.match(r'\s*const_next\s+(\d+)', line)
            type_match = re.match(r'\s*const\s+([A-Z0-9_]+)', line)
            if next_match: value = int(next_match.group(1))
            if type_match: self.types[type_match.group(1)] = value; value += 1
        effects = {'SUPER_EFFECTIVE':2.0, 'NOT_VERY_EFFECTIVE':0.5, 'NO_EFFECT':0.0}
        self.matchups = {}
        for line in (root / paths[3]).read_text().splitlines():
            m = re.match(r'\s*db\s+([A-Z0-9_]+),\s*([A-Z0-9_]+),\s*([A-Z0-9_]+)', line)
            if m and m.group(3) in effects:
                self.matchups[(self.types[m.group(1)], self.types[m.group(2)])] = effects[m.group(3)]

    def estimate(self, move_id, ours, enemy):
        move = self.moves.get(move_id)
        if not move: return {'supported':False, 'reason':'unknown_move'}
        if not move['power'] or move['effect'] != 'NO_ADDITIONAL_EFFECT':
            return {'supported':False, 'reason':'unsupported_or_status_effect', 'move':move['name'], 'effect':move['effect']}
        if ours['status'] or enemy['status']:
            return {'supported':False, 'reason':'status_effect_not_modelled', 'move':move['name']}
        typ = self.types[move['type']]
        attack = ours['special'] if typ >= 20 else ours['attack']
        defense = enemy['special'] if typ >= 20 else enemy['defense']
        if attack <= 0 or defense <= 0: return {'supported':False, 'reason':'invalid_stats'}
        effectiveness = math.prod(self.matchups.get((typ, t), 1.0) for t in set(enemy['type_ids']))
        stab = 1.5 if typ in ours['type_ids'] else 1.0
        # Battle structs contain the current battle stats. Crits, accuracy/evasion
        # stages and cartridge integer overflow/rounding are deliberately excluded.
        base = (((2 * ours['level'] / 5 + 2) * move['power'] * attack / defense) / 50) + 2
        hit = min(255, int(move['accuracy'] * 255 / 100)) / 256
        expected = base * stab * effectiveness * ((217 + 255) / (2 * 255)) * hit
        return {'supported':True, 'move':move['name'], 'expected_damage':expected, 'hit_probability_nominal':hit,
                'stab':stab, 'type_effectiveness':effectiveness, 'stat_basis':'current_battle_stats',
                'limitations':['integer_rounding_and_overflow', 'critical_hits', 'accuracy_and_evasion_stages']}


class BattleDriver(TrainerController):
    """Single semantic move interface for ordinary wild and trainer battles."""
    def __init__(self, pyboy, mode, frame_limit=6000):
        super().__init__(pyboy); self.mode = mode; self.frame_limit = frame_limit
        self.phase_counts = Counter(); self.last_phase = None

    def command_text(self):
        return self.pyboy.memory[BATTLE_FLAG] == self.mode and self.text(10,14,5) == _encoded('FIGHT')

    def battle_menu(self):
        m = self.pyboy.memory
        return (self.command_text() and m[BATTLE_TYPE] == 0 and self.text(16,16,3) == _encoded('RUN')
                and m[MENU_Y] == 14 and m[MENU_X] in (9,15))

    def move_menu(self):
        m = self.pyboy.memory
        return m[BATTLE_FLAG] == self.mode and m[MENU_Y] == 12 and m[MENU_X] == 5 and self.text(1,9,4) == _encoded('TYPE')

    def advance(self, max_frames=None, require_departure=False):
        start = self.frames; departed = not require_departure
        limit = self.frame_limit if max_frames is None else min(max_frames, self.frame_limit)
        while self.frames - start < limit:
            flag = self.pyboy.memory[BATTLE_FLAG]
            if flag != self.mode:
                return {0:'ended_unverified', 255:'defeat'}.get(flag, 'unexpected_battle_flag')
            menu = self.battle_menu()
            if not menu: departed = True
            if menu and departed:
                self.tick(8)
                if self.battle_menu(): return 'decision'
            phase = 'command_text' if self.command_text() else ('move_menu' if self.move_menu() else 'dialogue_or_unknown')
            self.last_phase = phase; self.phase_counts[phase] += 1
            if phase == 'command_text': self.tick(4); continue
            self.tick(32)
            if self.pyboy.memory[BATTLE_FLAG] == self.mode and not self.command_text(): self.advance_text()
        return 'frame_limit'


def legal_moves(memory, driver):
    if memory[BATTLE_FLAG] != driver.mode or not driver.battle_menu() or memory[PARTY_COUNT] != 1:
        raise ValueError('Unsupported battle menu or player party')
    ours, enemy = mon(memory, PLAYER), mon(memory, ENEMY)
    if any(not x['species_id'] or not 0 < x['hp'] <= x['max_hp'] for x in (ours, enemy)):
        raise ValueError('Invalid active combatant')
    disabled = memory[DISABLED_MOVE] >> 4
    choices = [i for i,(move,pp) in enumerate(zip(ours['moves'],ours['pp'])) if move and pp and i+1 != disabled]
    if not choices: raise ValueError('No supported legal move')
    return choices


def state(memory):
    try: xp = party_experience(memory)
    except ValueError: xp = []
    return {'battle_flag':int(memory[BATTLE_FLAG]), 'player':mon(memory,PLAYER), 'opponent':mon(memory,ENEMY),
            'party_experience':xp, 'map_id':int(memory[MAP_ID])}


def telemetry(before, after, action, frames, result):
    a,b=before['opponent'],after['opponent']
    xp_before,xp_after=before['party_experience'],after['party_experience']
    xp = None if len(xp_before)!=len(xp_after) or any(x['identity']!=y['identity'] for x,y in zip(xp_before,xp_after)) else sum(y['experience']-x['experience'] for x,y in zip(xp_before,xp_after))
    # Same-species replacements may exist, so an XP gain followed by a living
    # opponent or a rise in HP also makes the per-opponent delta ambiguous.
    same = ((a['species_id'],a['level'],a['max_hp']) == (b['species_id'],b['level'],b['max_hp'])
            and b['hp'] <= a['hp'] and not (xp is not None and xp > 0 and b['hp'] > 0))
    return {'action':action, 'move_id':before['player']['moves'][action], 'before':before, 'after':after,
            'opponent_replaced':not same, 'damage_dealt':a['hp']-b['hp'] if same else None,
            'damage_received':before['player']['hp']-after['player']['hp'], 'experience_gained':xp,
            'frames':frames, 'result':result}


def select_damage(memory, choices, knowledge):
    ours,enemy=mon(memory,PLAYER),mon(memory,ENEMY)
    details={i:knowledge.estimate(ours['moves'][i],ours,enemy) for i in choices}
    supported=[i for i in choices if details[i]['supported']]
    chosen=max(supported,key=lambda i:details[i]['expected_damage']) if supported else choices[0]
    return chosen, {'estimates':details, 'fallback':not bool(supported)}


def value(memory, outcome, defeated):
    player,enemy=mon(memory,PLAYER),mon(memory,ENEMY)
    if outcome=='defeat' or player['hp']==0:return -10.0
    result=player['hp']/max(1,player['max_hp'])-enemy['hp']/max(1,enemy['max_hp'])
    result += defeated - 0.1*int(bool(player['status'])) + 0.1*int(bool(enemy['status']))
    if outcome=='ended_unverified' and enemy['hp']==0: result+=1.0
    if outcome not in ('decision','ended_unverified','defeat'):result-=2.0
    return result


class Lookahead:
    """Bounded exact-RNG lookahead with a separate emulator and frame ledger."""
    def __init__(self, live, sim, mode, depth=1, frame_limit=6000, max_branches=32):
        if sim is live: raise ValueError('Simulator must be separate from live emulator')
        if depth not in (1,2) or frame_limit<1 or max_branches<1: raise ValueError('Invalid search budget')
        self.live,self.sim,self.mode,self.depth,self.frame_limit,self.max_branches = live,sim,mode,depth,frame_limit,max_branches
        self.simulated_frames=0;self.branches=0

    def choose(self, choices):
        live_bytes=snapshot(self.live); live_hash=sha(live_bytes)
        def search(data, depth, candidates, defeated):
            best=None
            for action in candidates:
                if self.branches>=self.max_branches: break
                self.branches+=1;self.sim.load_state(BytesIO(data))
                driver=BattleDriver(self.sim,self.mode,self.frame_limit)
                before=state(self.sim.memory)
                try:outcome=driver.command(BattleAction(action))
                except (ValueError,RuntimeError) as exc:outcome='controller_error:'+str(exc)
                self.simulated_frames+=driver.frames
                after=state(self.sim.memory)
                replacement=(before['opponent']['species_id'],before['opponent']['level'],before['opponent']['max_hp']) != (after['opponent']['species_id'],after['opponent']['level'],after['opponent']['max_hp'])
                gained = defeated + int(replacement)
                score=value(self.sim.memory,outcome,gained)
                if depth>1 and outcome=='decision' and self.branches<self.max_branches:
                    branch=snapshot(self.sim)
                    try: legal=legal_moves(self.sim.memory,driver)
                    except ValueError: legal=[]
                    if legal:
                        deeper=search(branch,depth-1,legal,gained)
                        if deeper is not None:score=deeper[1]
                if best is None or score>best[1]:best=(action,score)
            return best
        best=search(live_bytes,self.depth,choices,0)
        if sha(snapshot(self.live))!=live_hash:raise RuntimeError('Speculative search modified live emulator')
        if best is None:raise RuntimeError('Search exhausted budget without evaluating a candidate')
        return best[0], {'score':best[1], 'branches':self.branches,
                         'simulated_frames':self.simulated_frames, 'live_snapshot_sha256':live_hash,
                         'rng':'exact emulator snapshot; privileged internal RNG state'}


def run_battle(live, sim, strategy, knowledge, max_decisions=30, frame_limit=6000, max_branches=32):
    started=time.perf_counter(); mode=live.memory[BATTLE_FLAG]
    if mode not in (1,2):raise ValueError('Expected wild or trainer battle')
    driver=BattleDriver(live,mode,frame_limit); initial=state(live.memory)
    rival_before=event(live.memory,1317) if mode==2 and live.memory[MAP_ID]==33 else None
    records=[];sim_frames=0;branches=0
    try:
        outcome=driver.advance()
        while outcome=='decision' and len(records)<max_decisions:
            choices=legal_moves(live.memory,driver); selection={}
            if strategy=='C0':action=choices[0]
            elif strategy=='C1':action,selection=select_damage(live.memory,choices,knowledge)
            elif strategy in ('C2','C3'):
                search=Lookahead(live,sim,mode,1 if strategy=='C2' else 2,frame_limit,max_branches)
                action,selection=search.choose(choices);sim_frames+=search.simulated_frames;branches+=search.branches
            else:raise ValueError('Unknown strategy')
            before=state(live.memory); frames=driver.frames
            outcome=driver.command(BattleAction(action));after=state(live.memory)
            row=telemetry(before,after,action,driver.frames-frames,outcome);row['selection']=selection;records.append(row)
        if outcome=='decision':outcome='decision_limit'
    except (ValueError,RuntimeError) as exc:
        outcome='unsupported_or_controller_error';error=str(exc)
    else:error=None
    # Settle script only after ordinary battle exit. The named Route 22 event is
    # stronger evidence than the mere disappearance of a battle screen.
    post_frames=0
    if outcome=='ended_unverified':
        start=driver.frames
        for _ in range(10):driver.advance_text()
        post_frames=driver.frames-start
    final=state(live.memory)
    if outcome=='ended_unverified':
        if rival_before is False and event(live.memory,1317):outcome='verified_victory'
        elif mode==1 and records and final['player']['hp']>0 and records[-1]['experience_gained'] and records[-1]['experience_gained']>0 and records[-1]['after']['opponent']['hp']==0:
            outcome='verified_victory'
    return {'strategy':strategy,'mode':'wild' if mode==1 else 'trainer','outcome':outcome,'error':error,
            'initial':initial,'final':final,'decisions':records,'actual_frames':driver.frames,
            'opponents_defeated_with_xp_evidence':sum(1 for row in records if row['experience_gained'] is not None and row['experience_gained']>0),
            'post_battle_frames':post_frames,'simulated_frames':sim_frames,'search_branches':branches,
            'last_phase':driver.last_phase,'phase_counts':dict(driver.phase_counts),
            'wall_seconds':time.perf_counter()-started}
