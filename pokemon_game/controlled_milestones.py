"""Conservative milestone predicates for the pinned Pokémon Red ROM."""
from pokemon_game.state_encoder import BADGES, EVENT_FLAGS, MAP_ID

EVENTS = {
    'M02': ('Obtain starter Pokémon', 'EVENT_GOT_STARTER', 34),
    'M03': ('Complete initial rival encounter', 'EVENT_BATTLED_RIVAL_IN_OAKS_LAB', 35),
    'M05': ("Obtain Oak's Parcel", 'EVENT_GOT_OAKS_PARCEL', 57),
    'M06': ("Deliver Oak's Parcel", 'EVENT_OAK_GOT_PARCEL', 56),
    'M07': ('Obtain Pokédex', 'EVENT_GOT_POKEDEX', 37),
    'M11': ('Defeat Brock', 'EVENT_BEAT_BROCK', 119),
}
MAPS = {
    'M04': ('Reach Viridian City', 'VIRIDIAN_CITY', 1),
    'M08': ('Reach Route 2', 'ROUTE_2', 13),
    'M09': ('Enter Viridian Forest', 'VIRIDIAN_FOREST', 51),
    'M10': ('Reach Pewter City', 'PEWTER_CITY', 2),
}
HOUSE = (37, 38)
VERSION = 'pokemon-red-milestones-v1'


def flag(memory, offset):
    return bool(memory[EVENT_FLAGS + offset // 8] & (1 << (offset % 8)))


class MilestoneTracker:
    """Separate proof of inherited progress from observed transitions.

    Map position cannot prove the player has never previously visited another
    map, so historical credit for map-entry milestones may remain unknown.
    """
    def __init__(self, memory, lookups):
        for _, (_, name, expected) in EVENTS.items():
            if lookups['events'][name]['id'] != expected:
                raise ValueError(f'Unrecognized event mapping: {name}')
        for _, (_, name, expected) in MAPS.items():
            if lookups['maps'][name]['id'] != expected:
                raise ValueError(f'Unrecognized map mapping: {name}')
        if (lookups['maps']['REDS_HOUSE_1F']['id'], lookups['maps']['REDS_HOUSE_2F']['id']) != HOUSE:
            raise ValueError('Unrecognized Red house map mapping')
        self.initial_map = memory[MAP_ID]
        self.previous_map = self.initial_map
        self.initial = {key: flag(memory, offset) for key, (_, _, offset) in EVENTS.items()}
        self.initial['M12'] = bool(memory[BADGES] & 1)
        self.initial['M01'] = True if self.initial['M02'] else None
        for key, (_, _, map_id) in MAPS.items():
            self.initial[key] = True if self.initial_map == map_id else None
        # Obtaining the parcel requires visiting Viridian Mart in the pinned game.
        if self.initial['M05'] or self.initial['M06']:
            self.initial['M04'] = True
        self.observed = {key: False for key in (*EVENTS, *MAPS, 'M01', 'M12')}
        self.first_transition = {}

    def observe(self, memory, transition):
        current = memory[MAP_ID]
        reached = {'M01': self.previous_map in HOUSE and current not in HOUSE,
                   'M12': bool(memory[BADGES] & 1)}
        reached.update({key: flag(memory, offset) for key, (_, _, offset) in EVENTS.items()})
        reached.update({key: current == map_id for key, (_, _, map_id) in MAPS.items()})
        for key, value in reached.items():
            if value and not self.observed[key]:
                self.observed[key] = True
                self.first_transition[key] = transition
        self.previous_map = current

    def results(self):
        descriptions = {key: value[0] for key, value in EVENTS.items()}
        descriptions.update({key: value[0] for key, value in MAPS.items()})
        descriptions.update({'M01': "Leave Red's house", 'M12': 'Acquire Boulder Badge'})
        rows = []
        for key in sorted(descriptions):
            inherited = self.initial[key]
            new = False if inherited is True else (self.observed[key] if inherited is False else None)
            rows.append({'id': key, 'description': descriptions[key], 'inherited_at_start': inherited,
                'observed_during_evaluation': self.observed[key], 'newly_achieved': new,
                'first_observed_world_transition': self.first_transition.get(key),
                'evidence': (EVENTS[key][1] if key in EVENTS else
                             'Boulder Badge ownership bit' if key == 'M12' else
                             'map transition or map ID; prior visitation may be unknown')})
        return rows
