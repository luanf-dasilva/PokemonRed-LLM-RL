"""Produce deterministic QA examples and readable documents from canonical facts."""
import hashlib
import json
from collections import defaultdict

from pokemon_rag.knowledge.pret_pokered import name


def facts(record):
    a, kind, entity = record['attributes'], record['category'], record['entity']
    qa = []
    if kind == 'species':
        types = ' and '.join(name(t) for t in a['types'])
        qa.append((f'What type is {entity} in Pokémon Red?', types))
        for stat in ('hp', 'attack', 'defense', 'speed', 'special'):
            qa.append((f'What is {entity}’s base {stat} stat in Pokémon Red?', str(a['base_stats'][stat])))
        if a['initial_moves']:
            qa.append((f'Which moves are listed in {entity}’s base data in Pokémon Red?',
                       ', '.join(name(m) for m in a['initial_moves'])))
    elif kind == 'move':
        qa.extend([(f'What type is {entity} in Pokémon Red?', name(a['type'])),
                   (f'What base power does the Pokémon Red data list for {entity}?',
                    f"{a['base_power_byte']}; the move effect can change actual damage."),
                   (f'What nominal accuracy does {entity} have in Pokémon Red?',
                    f"{a['nominal_accuracy_percent']}%; actual hit probability can differ."),
                   (f'What is {entity}’s base PP in Pokémon Red?', str(a['base_pp']))])
    elif kind == 'learnset':
        levels = defaultdict(list)
        for entry in a['level_up']:
            levels[entry['move']].append(entry['level'])
        for move, values in levels.items():
            qa.append((f'At what level does {entity} learn {name(move)} in Pokémon Red?',
                       ', '.join(str(v) for v in values)))
    elif kind == 'trainer_party':
        party = ', '.join(f"level {p['level']} {name(p['species'])}" for p in a['party'])
        qa.append((f"What Pokémon are in {a['trainer_class']} party {a['party_index']} in Pokémon Red?", party))
    elif kind == 'type_matchup':
        qa.append((f"What is the {name(a['attacking_type'])}-type multiplier against {name(a['defending_type'])} in Pokémon Red?",
                   f"{a['multiplier']:g}×"))
    elif kind == 'map':
        qa.append((f"Which map is connected to {name(a['map'])} to the {a['direction']} in Pokémon Red?",
                   f"{name(a['neighbor'])}. Access may depend on game conditions."))
    elif kind == 'wild_encounter':
        species = sorted({name(slot['species']) for slot in a['slots']})
        qa.append((f"Which Pokémon appear in the {a['medium']} encounter table for {entity} in Pokémon Red?",
                   ', '.join(species)))
    elif kind == 'item' and a['price_table_value'] > 0:
        qa.append((f'What price does the item data list for {entity} in Pokémon Red?',
                   f"{a['price_table_value']} Pokédollars; this does not establish where it can be bought."))
    elif kind == 'story_progression':
        event = a.get('event')
        if event and a.get('target'):
            qa.append((f'Where is the target for {event} in Pokémon Red?', a['target']))
        if event and a.get('prerequisites'):
            qa.append((f'What is required before {event} in Pokémon Red?', '; '.join(a['prerequisites'])))
        if event and a.get('unlocks'):
            qa.append((f'What does {event} unlock in Pokémon Red?', '; '.join(a['unlocks'])))
    return qa


def sections(records):
    output = []
    for row in records:
        pairs = facts(row)
        if row['category'] == 'walkthrough':
            text = row['attributes']['text']
        elif pairs:
            text = '\n'.join(f'{q} {a}' for q, a in pairs)
            if row['category'] == 'move':
                text += '\nPower is a data-table value; special effects can change move behavior. Nominal accuracy is not a guarantee of a hit.'
        else:
            text = f"Pokémon Red {row['category']}: {row['entity']}. " + json.dumps(row['attributes'], ensure_ascii=False, sort_keys=True)
        source = row['source']
        site = ('pret' if row['id'].startswith('pret:') else 'pokeapi' if row['id'].startswith('pokeapi:') else
                'bulbapedia' if row['category'] == 'walkthrough' else 'curated')
        output.append({'part': row['attributes'].get('part'), 'location': row['attributes'].get('location', ''),
            'section': f"{row['category']} > {row['entity']}", 'text': text,
            'source': source['url'], 'source_section': source['path'], 'site': site,
            'category': row['category'], 'game': 'Pokémon Red and Blue', 'generation': 1, 'version': 'red',
            'scope': ('pinned pret Gen I Red disassembly' if site == 'pret' else
                      'pokeapi red-blue level-up learnset' if site == 'pokeapi' else
                      'generation I walkthrough' if site == 'bulbapedia' else 'manually authored source-grounded knowledge'),
            'record_id': row['id'], 'source_revision': source['revision'], 'source_sha256': source['sha256'],
            'verification_status': row['verification_status']})
    return output


def generate(records):
    rows, seen = [], set()
    for record in records:
        for question, answer in facts(record):
            key = (question.casefold(), answer.casefold())
            if key in seen:
                continue
            seen.add(key)
            digest = hashlib.sha256((record['id'] + '\0' + question).encode()).hexdigest()[:20]
            rows.append({'id': 'qa:' + digest, 'question': question, 'answer': answer,
                         'stage': 'deterministic_structured', 'record_ids': [record['id']],
                         'source_urls': [source['url'] for source in [record['source'], *record['additional_sources']]],
                         'verification_status': record['verification_status']})
    return rows
