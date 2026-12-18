"""Hybrid lexical/dense retrieval over a canonical corpus and optional entity links."""
import math
import re
from collections import Counter, defaultdict

from pokemon_rag.knowledge.relationships import KnowledgeStore
from pokemon_rag.retrieval_experiments import generation_one_verified


def tokens(text):
    return re.findall(r'\w+', text.casefold(), flags=re.UNICODE)


class HybridRetriever:
    def __init__(self, dense, canonical_path):
        self.dense = dense
        self.store = KnowledgeStore(canonical_path)
        self.docs = [d for d in dense.chunks if generation_one_verified(d)]
        if not self.docs:
            raise ValueError('No eligible documents')
        self.tf, self.df, self.by_record = {}, Counter(), defaultdict(list)
        lengths = []
        for doc in self.docs:
            terms = tokens(doc['section'] + ' ' + doc['text'])
            self.tf[doc['id']] = Counter(terms)
            self.df.update(set(terms))
            self.by_record[doc.get('record_id')].append(doc)
            lengths.append(len(terms))
        self.average_length = sum(lengths) / len(lengths) or 1.0

    def retrieve(self, query, k=4, predicate=None, *, expand_links=False):
        if not isinstance(query, str) or not query.strip():
            raise ValueError('Query must be a nonempty string')
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError('k must be positive')
        eligible = [d for d in self.docs if predicate is None or predicate(d)]
        if not eligible:
            return []
        words, n = set(tokens(query)), len(self.docs)
        scores = {}
        for doc in eligible:
            tf = self.tf[doc['id']]
            length = sum(tf.values())
            score = 0.0
            for word in words:
                count = tf[word]
                if count:
                    idf = math.log(1 + (n - self.df[word] + 0.5) / (self.df[word] + 0.5))
                    score += idf * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * length / self.average_length))
            if score:
                scores[doc['id']] = score
        lexical = sorted((d for d in eligible if d['id'] in scores), key=lambda d: (-scores[d['id']], d['id']))[:30]
        allowed = lambda d: generation_one_verified(d) and (predicate is None or predicate(d))
        dense = self.dense.retrieve(query, k=min(30, len(eligible)), predicate=allowed)
        combined, docs = defaultdict(float), {}
        for group in (lexical, dense):
            for rank, doc in enumerate(group, 1):
                docs[doc['id']] = doc
                combined[doc['id']] += 1 / (60 + rank)
        if expand_links:
            seeds = sorted(combined, key=lambda key: (-combined[key], key))[:4]
            for seed in seeds:
                record_id = docs[seed].get('record_id')
                if record_id not in self.store.records:
                    continue
                for record in self.store.related(record_id, depth=2, limit=20):
                    for doc in self.by_record.get(record['id'], []):
                        if predicate is not None and not predicate(doc):
                            continue
                        docs[doc['id']] = doc
                        combined[doc['id']] += 0.002
        order = sorted(combined, key=lambda key: (-combined[key], key))[:k]
        return [{**docs[key], 'hybrid_score': combined[key]} for key in order]
