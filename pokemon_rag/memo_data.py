"""Synthesize MeMo-inspired reflection QA records from the Gen I corpus."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import requests
from pydantic import BaseModel, ConfigDict

from pokemon_rag.planner import MODEL, OLLAMA_URL
from pokemon_rag.retrieval_experiments import generation_one_verified


class Pair(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    question: str
    answer: str


class Pairs(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    pairs: list[Pair]


def ask_model(prompt, *, model=MODEL, url=OLLAMA_URL, timeout=180):
    response = requests.post(url, timeout=timeout, json={
        'model': model, 'messages': [{'role': 'system', 'content':
            'Create factual, self-contained question-answer pairs about original Game Boy Pokémon Red. '
            'Use only the provided material. Do not add unverified facts. '
            'Never put source IDs or URLs in questions or answers. Return JSON.'},
            {'role': 'user', 'content': prompt}],
        'format': Pairs.model_json_schema(), 'stream': False, 'think': False,
        'options': {'temperature': 0}})
    response.raise_for_status()
    return [p.model_dump() for p in Pairs.model_validate_json(response.json()['message']['content']).pairs
            if p.question.strip() and p.answer.strip()]


def synthesize(chunks, generate=ask_model, max_pairs=12):
    """Return source-attributed examples; LLM verification is not proof of accuracy."""
    rows, by_group = [], defaultdict(list)
    seen = set()

    def add(pairs, stage, sources):
        added = []
        for pair in pairs[:max_pairs]:
            item = Pair.model_validate(pair)
            question, answer = item.question.strip(), item.answer.strip()
            if any(d['id'] in question or d['id'] in answer or d['source'] in question or d['source'] in answer
                   for d in sources):
                continue
            key = (question.casefold(), answer.casefold())
            if not question or not answer or key in seen:
                continue
            seen.add(key)
            row = {'question': question, 'answer': answer, 'stage': stage,
                   'source_ids': [d['id'] for d in sources],
                   'source_urls': sorted({d['source'] for d in sources})}
            rows.append(row)
            added.append(row)
        return added

    for chunk in chunks:
        if not generation_one_verified(chunk):
            continue
        if not chunk.get('id') or not chunk.get('text'):
            raise ValueError('Eligible chunks need an ID and text')
        passage = f"Section: {chunk['section']}\n{chunk['text']}"
        raw = generate('Extract direct and implied, supported factual QA pairs from this passage.\n' + passage)
        merged = generate('Combine related facts into additional self-contained QA pairs.\n' + json.dumps(raw))
        verified = generate('Using the passage, discard unsupported pairs and rewrite the rest so both '
                            'questions and answers are self-contained.\nPASSAGE:\n' + passage +
                            '\nPAIRS:\n' + json.dumps(raw + merged))
        accepted = add(verified, 'verified', [chunk])
        entity = generate('Create additional QA pairs identifying named entities from their attributes, '
                          'using only these facts.\n' + json.dumps(verified))
        entity = generate('Discard unsupported pairs and make the remaining questions and answers '
                          'self-contained using the passage.\nPASSAGE:\n' + passage +
                          '\nPAIRS:\n' + json.dumps(entity))
        accepted += add(entity, 'entity', [chunk])
        group = (chunk.get('location') or chunk.get('section') or '').strip().casefold()
        by_group[group].append((chunk, accepted))
    for group in by_group.values():
        # Interleave source documents so a bounded group can contain distinct documents.
        by_source = defaultdict(list)
        for entry in group:
            by_source[entry[0]['source']].append(entry)
        interleaved = []
        while any(by_source.values()):
            for entries in by_source.values():
                if entries:
                    interleaved.append(entries.pop(0))
        for start in range(0, len(interleaved), 4):
            subset = interleaved[start:start + 4]
            sources = [d for d, pairs in subset if pairs]
            if len({d['source'] for d in sources}) < 2:
                continue
            facts = [p for _, pairs in subset for p in pairs]
            cross = generate('Create QA pairs that combine supported information from at least two '
                             'different source IDs in these facts. Avoid speculation.\n' + json.dumps(facts))
            cross = generate('Discard pairs not supported by these passages and make the rest '
                             'self-contained.\nPASSAGES:\n' + json.dumps([d['text'] for d in sources]) +
                             '\nPAIRS:\n' + json.dumps(cross))
            add(cross, 'cross_document', sources)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chunks', type=Path, default=Path('pokemon_rag/data/expanded-bulbapedia-clean/chunks.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--url', default=OLLAMA_URL)
    parser.add_argument('--max-chunks', type=int, help='Optional small pilot; omit for all eligible chunks')
    parser.add_argument('--timeout', type=float, default=180, help='Per-request timeout in seconds')
    args = parser.parse_args()
    if args.max_chunks is not None and args.max_chunks < 1:
        parser.error('--max-chunks must be positive')
    if args.timeout <= 0:
        parser.error('--timeout must be positive')
    if args.output.exists():
        raise FileExistsError(args.output)
    chunks = [d for d in json.loads(args.chunks.read_text()) if generation_one_verified(d)]
    if args.max_chunks:
        chunks = chunks[:args.max_chunks]
    if not chunks:
        raise ValueError('No eligible Gen I source chunks')
    calls = 0

    def generate(prompt):
        nonlocal calls
        calls += 1
        print(f'[MeMo] Generating or checking reflection batch {calls} for {len(chunks)} source chunks.', flush=True)
        return ask_model(prompt, model=args.model, url=args.url, timeout=args.timeout)

    records = synthesize(chunks, generate)
    if not records:
        raise ValueError('Generator returned no usable reflection pairs')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create protects an earlier dataset if another process uses the same path.
    with args.output.open('x', encoding='utf-8') as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    metadata = {'corpus_sha256': hashlib.sha256(args.chunks.read_bytes()).hexdigest(),
                'generator_model': args.model, 'eligible_chunks_used': len(chunks), 'examples': len(records),
                'limitations': ['Generated and model-checked; human factual verification is still required.',
                                'Source attribution is training provenance, not proof of inference-time support.']}
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
