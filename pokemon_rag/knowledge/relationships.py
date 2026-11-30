"""Read-only entity-linked exploration over canonical records."""
import json
from collections import defaultdict, deque
from pathlib import Path


class KnowledgeStore:
    def __init__(self, path):
        rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
        self.records = {r['id']: r for r in rows}
        if len(self.records) != len(rows):
            raise ValueError('Duplicate canonical record ID')
        self.names, self.links = defaultdict(set), defaultdict(set)
        for row in rows:
            self.names[row['entity'].casefold()].add(row['id'])
            if row['category'] == 'trainer_party':
                self.names[row['attributes']['trainer_class'].casefold()].add(row['id'])
            for relation in row['relations']:
                target = relation['target']
                self.links[row['id']].add(target)
                self.links[target].add(row['id'])

    def find(self, entity):
        if not isinstance(entity, str) or not entity.strip():
            raise ValueError('Entity must be a nonempty string')
        return [self.records[key] for key in sorted(self.names.get(entity.strip().casefold(), set()))]

    def related(self, record_id, depth=1, limit=50):
        if record_id not in self.records:
            raise KeyError(record_id)
        if isinstance(depth, bool) or not isinstance(depth, int) or not 1 <= depth <= 4:
            raise ValueError('depth must be an integer from 1 to 4')
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError('limit must be an integer from 1 to 1000')
        visited, pending, results = {record_id}, deque([(record_id, 0)]), []
        while pending:
            node, distance = pending.popleft()
            if distance == depth:
                continue
            for neighbor in sorted(self.links[node]):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                if neighbor in self.records:
                    results.append(self.records[neighbor])
                    if len(results) == limit:
                        return results
                pending.append((neighbor, distance + 1))
        return results
