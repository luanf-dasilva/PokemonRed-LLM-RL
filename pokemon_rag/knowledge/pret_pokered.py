"""Extract scoped facts from the pinned pret/pokered Red disassembly."""
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from pokemon_game.pret_data import REVISION, parse_constants, parse_map_graph
from pokemon_rag.knowledge.schemas import KnowledgeRecord

BASE = f'https://github.com/pret/pokered/blob/{REVISION}/'


def source(root, relative):
    return {'url': BASE + relative, 'path': relative, 'revision': REVISION,
            'sha256': hashlib.sha256((root / relative).read_bytes()).hexdigest()}


def record(root, category, key, name, attributes, relative, relations=(), additional_paths=()):
    return KnowledgeRecord.model_validate({'id': f'pret:{category}:{key}', 'category': category,
        'entity': name, 'attributes': attributes, 'relations': list(relations),
        'source': source(root, relative), 'additional_sources': [source(root, p) for p in additional_paths]}).model_dump()


def name(value):
    replacements = {'PSYCHIC_TYPE': 'Psychic', 'PSYCHIC_M': 'Psychic',
                    'NIDORAN_M': 'Nidoran♂', 'NIDORAN_F': 'Nidoran♀',
                    'MR_MIME': 'Mr. Mime', 'FARFETCHD': "Farfetch'd"}
    return replacements.get(value, value.replace('_', ' ').title())


def area_name(value):
    return re.sub(r'(?<=[a-z])(?=[A-Z0-9])|(?<=[A-Z])(?=[A-Z][a-z])', ' ', value)


def red_lines(text):
    """Resolve only the source's known Red/Blue conditional blocks; reject others."""
    stack, active = [], True
    for original in text.splitlines():
        line = original.strip().split(';', 1)[0].strip()
        if line.startswith('IF '):
            match = re.fullmatch(r'IF\s+DEF\(_(RED|BLUE)\)', line)
            if not match:
                raise ValueError(f'Unsupported conditional: {line}')
            condition = match.group(1) == 'RED'
            stack.append((active, condition))
            active = active and condition
        elif line == 'ELSE':
            if not stack:
                raise ValueError('Unmatched ELSE')
            parent, condition = stack[-1]
            active = parent and not condition
        elif line == 'ENDC':
            if not stack:
                raise ValueError('Unmatched ENDC')
            active = stack.pop()[0]
        elif active:
            yield original
    if stack:
        raise ValueError('Unclosed conditional')


def extract(root):
    root = Path(root)
    pinned = json.loads(Path('research/pokered/source_manifest.json').read_text())
    if pinned['revision'] != REVISION:
        raise ValueError('Unexpected source revision')
    for path, digest in pinned['files'].items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Pinned source checksum mismatch: {path}')
    expanded = json.loads(Path('research/pokered/canonical_source_manifest.json').read_text())
    if expanded.get('revision') != REVISION:
        raise ValueError('Unexpected expanded-source revision')
    for path, digest in expanded['files'].items():
        if hashlib.sha256((root / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Expanded-source checksum mismatch: {path}')
    for pattern in ('data/pokemon/base_stats/*.asm', 'data/maps/headers/*.asm',
                    'data/maps/objects/*.asm', 'data/wild/maps/*.asm'):
        actual = {str(p.relative_to(root)) for p in root.glob(pattern)}
        expected = {p for p in expanded['files'] if Path(p).match(pattern)}
        if actual != expected:
            raise ValueError(f'Expanded-source file set mismatch: {pattern}')
    records = []
    move_path = 'data/moves/moves.asm'
    moves = {}
    for line in (root / move_path).read_text().splitlines():
        match = re.fullmatch(r'\s*move\s+([A-Z0-9_]+)\s*,\s*([A-Z0-9_]+)\s*,\s*(\d+)\s*,\s*([A-Z0-9_]+)\s*,\s*(\d+)\s*,\s*(\d+)\s*', line)
        if match:
            key, effect, power, typ, accuracy, pp = match.groups()
            moves[key] = {'type': typ, 'base_power_byte': int(power), 'nominal_accuracy_percent': int(accuracy),
                          'base_pp': int(pp), 'effect': effect}
            records.append(record(root, 'move', key, name(key), moves[key], move_path,
                                  [{'relation': 'has_type', 'target': f'type:{typ}'}]))
    if len(moves) != 165:
        raise ValueError(f'Expected 165 moves, got {len(moves)}')

    species = {}
    paths = sorted((root / 'data/pokemon/base_stats').glob('*.asm'))
    for path in paths:
        text = path.read_text()
        match = re.search(r'db\s+DEX_([A-Z0-9_]+)\s*;[^\n]*\n\s*\n\s*db\s+(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*', text)
        types = re.search(r'db\s+([A-Z0-9_]+)\s*,\s*([A-Z0-9_]+)\s*;\s*type', text)
        if not match or not types:
            raise ValueError(f'Unrecognized species data in {path}')
        key, hp, attack, defense, speed, special = match.groups()
        typ = list(dict.fromkeys(types.groups()))
        initial = re.search(r'db\s+([^;\n]+)\s*;\s*level 1 learnset', text)
        catch = re.search(r'db\s+(\d+)\s*;\s*catch rate', text)
        experience = re.search(r'db\s+(\d+)\s*;\s*base exp', text)
        if not all((initial, catch, experience)):
            raise ValueError(f'Unrecognized additional species data in {path}')
        initial_moves = [x.strip() for x in initial.group(1).split(',') if x.strip() != 'NO_MOVE']
        if any(m not in moves for m in initial_moves):
            raise ValueError(f'Unknown initial move in {path}')
        species[key] = {'base_stats': dict(zip(('hp', 'attack', 'defense', 'speed', 'special'),
                                                 map(int, (hp, attack, defense, speed, special)))), 'types': typ,
                        'catch_rate_byte': int(catch.group(1)), 'base_experience': int(experience.group(1)),
                        'initial_moves': initial_moves}
        rel = ([{'relation': 'has_type', 'target': f'type:{t}'} for t in typ] +
               [{'relation': 'initial_move', 'target': f'pret:move:{m}'} for m in initial_moves])
        records.append(record(root, 'species', key, name(key), species[key], str(path.relative_to(root)), rel))
    if len(species) != 151:
        raise ValueError(f'Expected 151 species, got {len(species)}')

    learn_path = 'data/pokemon/evos_moves.asm'
    entries = {}
    for match in re.finditer(r'^([A-Za-z0-9]+)EvosMoves:\s*\n(.*?)(?=^[A-Za-z0-9]+EvosMoves:|\Z)',
                             (root / learn_path).read_text(), re.M | re.S):
        entries[match.group(1).upper()] = match.group(2)
    for key in species:
        block = entries.get(key.replace('_', ''))
        if block is None:
            raise ValueError(f'Missing evolution and learnset data for {key}')
        phase, evolutions, learned = 0, [], []
        for line in block.splitlines():
            match = re.fullmatch(r'\s*db\s+([^;]+?)(?:\s*;.*)?', line)
            if not match:
                continue
            fields = [v.strip() for v in match.group(1).split(',')]
            if fields == ['0']:
                phase += 1
                if phase == 2:
                    break
                continue
            if phase == 0:
                if fields[0] not in {'EVOLVE_LEVEL', 'EVOLVE_ITEM', 'EVOLVE_TRADE'} or fields[-1] not in species:
                    raise ValueError(f'Unknown evolution data for {key}: {fields}')
                evolutions.append({'method': fields[0], 'parameters': fields[1:-1], 'target': fields[-1]})
            elif phase == 1:
                if len(fields) != 2 or not fields[0].isdigit() or fields[1] not in moves:
                    raise ValueError(f'Unknown learnset data for {key}: {fields}')
                learned.append({'level': int(fields[0]), 'move': fields[1]})
        if phase != 2:
            raise ValueError(f'Unterminated learnset for {key}')
        rel = ([{'relation': 'learns_move', 'target': f'pret:move:{m["move"]}',
                 'attributes': {'level': m['level']}} for m in learned] +
               [{'relation': 'evolves_into', 'target': f'pret:species:{e["target"]}',
                 'attributes': {'method': e['method'], 'parameters': e['parameters']}} for e in evolutions])
        records.append(record(root, 'learnset', key, name(key), {'species': key, 'level_up': learned,
                                                                  'evolutions': evolutions}, learn_path, rel))

    matchup_path = 'data/types/type_matchups.asm'
    effects = {'SUPER_EFFECTIVE': 2.0, 'NOT_VERY_EFFECTIVE': 0.5, 'NO_EFFECT': 0.0}
    for line in (root / matchup_path).read_text().splitlines():
        match = re.fullmatch(r'\s*db\s+([A-Z_]+)\s*,\s*([A-Z_]+)\s*,\s*([A-Z_]+)\s*', line)
        if match:
            attack, defender, effect = match.groups()
            if effect not in effects:
                raise ValueError(f'Unknown type effect {effect}')
            attrs = {'attacking_type': attack, 'defending_type': defender, 'multiplier': effects[effect]}
            records.append(record(root, 'type_matchup', f'{attack}:{defender}', f'{name(attack)} versus {name(defender)}',
                                  attrs, matchup_path, [{'relation': 'attacking_type', 'target': f'type:{attack}'},
                                                        {'relation': 'defending_type', 'target': f'type:{defender}'}]))

    trainer_path = 'data/trainers/parties.asm'
    current, count = None, defaultdict(int)
    for line in (root / trainer_path).read_text().splitlines():
        label = re.fullmatch(r'([A-Za-z0-9]+)Data:', line.strip())
        if label:
            current = label.group(1)
            continue
        match = re.fullmatch(r'\s*db\s+(.+?)\s*(?:;.*)?', line)
        if not current or not match:
            continue
        fields = [x.strip() for x in match.group(1).split(',')]
        if fields[-1] != '0':
            raise ValueError(f'Unterminated trainer party: {line}')
        fields = fields[:-1]
        if fields[0] == '$FF':
            if (len(fields) - 1) % 2:
                raise ValueError(f'Invalid individual levels: {line}')
            party = [{'level': int(fields[i]), 'species': fields[i + 1]} for i in range(1, len(fields), 2)]
        else:
            party = [{'level': int(fields[0]), 'species': mon} for mon in fields[1:]]
        if any(p['species'] not in species or not 1 <= p['level'] <= 100 for p in party):
            raise ValueError(f'Unknown species/level in trainer party: {line}')
        count[current] += 1
        key = f'{current}:{count[current]}'
        relations = [{'relation': 'has_party_species', 'target': f'pret:species:{p["species"]}',
                      'attributes': {'level': p['level']}} for p in party]
        records.append(record(root, 'trainer_party', key, f'{current} party {count[current]}',
                              {'trainer_class': current, 'party_index': count[current], 'party': party}, trainer_path, relations))

    maps = parse_constants((root / 'constants/map_constants.asm').read_text(), 'maps')
    edges, unresolved = parse_map_graph(root, maps)
    for edge in edges:
        if edge['kind'] != 'connection':
            continue
        relpath = edge['source'].removeprefix(BASE)
        key = f"{edge['from']}:{edge['direction']}:{edge['to']}"
        attrs = {'map': edge['from'], 'direction': edge['direction'].lower(), 'neighbor': edge['to'],
                 'access_note': 'Static map connection; may require story items or other conditions.'}
        records.append(record(root, 'map', key, name(edge['from']), attrs, relpath,
                              [{'relation': 'connects_to', 'target': f'map:{edge["to"]}',
                                'attributes': {'direction': edge['direction'].lower()}}]))

    slot_path = 'data/wild/probabilities.asm'
    probabilities = [int(x) for x in re.findall(r'^\s*wild_chance\s+(\d+)', (root / slot_path).read_text(), re.M)]
    if len(probabilities) != 10 or sum(probabilities) != 256:
        raise ValueError('Unexpected encounter slot probabilities')
    for path in sorted((root / 'data/wild/maps').glob('*.asm')):
        area, medium, rate, slots = path.stem, None, None, []
        for line in red_lines(path.read_text()):
            text = line.split(';', 1)[0].strip()
            start = re.fullmatch(r'def_(grass|water)_wildmons\s+(\d+)', text)
            end = re.fullmatch(r'end_(grass|water)_wildmons', text)
            item = re.fullmatch(r'db\s+(\d+)\s*,\s*([A-Z0-9_]+)', text)
            if start:
                if medium is not None:
                    raise ValueError(f'Nested wild encounter tables: {path}')
                medium, rate, slots = start.group(1), int(start.group(2)), []
            elif item and medium:
                level, mon = item.groups()
                slots.append({'level': int(level), 'species': mon})
            elif end:
                if medium != end.group(1) or len(slots) != (10 if rate else 0):
                    raise ValueError(f'Invalid Red encounter table: {path}')
                if slots:
                    for slot, chance in zip(slots, probabilities):
                        if slot['species'] not in species:
                            raise ValueError(f'Unknown encounter species {slot["species"]}')
                        slot['weight_out_of_256'] = chance
                    attrs = {'area_label': area, 'medium': medium, 'encounter_rate_byte': rate,
                             'slots': slots, 'probability_note': 'Slot weights are conditional on an encounter.'}
                    rel = [{'relation': 'encounters_species', 'target': f'pret:species:{s}'}
                           for s in sorted({slot['species'] for slot in slots})]
                    records.append(record(root, 'wild_encounter', f'{area}:{medium}', area_name(area),
                                          attrs, str(path.relative_to(root)), rel, [slot_path]))
                medium = None
        if medium is not None:
            raise ValueError(f'Unclosed wild encounter table: {path}')
    item_path = 'data/items/prices.asm'
    items = parse_constants((root / 'constants/item_constants.asm').read_text(), 'items')
    for line in (root / item_path).read_text().splitlines():
        match = re.fullmatch(r'\s*bcd3\s+(\d+)\s*;\s*([A-Z0-9_]+)\s*', line)
        if match and match.group(2) in items:
            price, key = match.groups()
            records.append(record(root, 'item', key, name(key), {'price_table_value': int(price),
                'item_id': items[key]['id'], 'availability_note': 'Price table value does not establish shop availability.'}, item_path))
    return records, {'map_warps_not_exported': sum(e['kind'] == 'warp' for e in edges),
                     'unresolved_dynamic_warps': len(unresolved), 'species': len(species), 'moves': len(moves)}
