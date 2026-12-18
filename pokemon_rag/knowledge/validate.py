"""Check corpus invariants before producing training and retrieval artifacts."""
from pokemon_rag.knowledge.schemas import KnowledgeRecord


def validate_records(records):
    ids = set()
    for row in records:
        record = KnowledgeRecord.model_validate(row)
        if record.id in ids:
            raise ValueError(f'Duplicate canonical record ID: {record.id}')
        ids.add(record.id)
        if not record.entity.strip() or not record.source.url.startswith('https://'):
            raise ValueError(f'Invalid entity or source: {record.id}')
        if record.id.startswith('pret:') and (len(record.source.revision) != 40 or record.source.revision not in record.source.url):
            raise ValueError(f'Unpinned pret source: {record.id}')
    for row in records:
        for relation in row['relations']:
            target = relation['target']
            if target.startswith('pret:') and target not in ids:
                raise ValueError(f'Unresolved canonical relation {target} in {row["id"]}')


def validate_qa(rows, records):
    ids = {r['id'] for r in records}
    answers, qa_ids = {}, set()
    for row in rows:
        if row['id'] in qa_ids or not row['question'].strip() or not row['answer'].strip():
            raise ValueError('Duplicate or empty QA record')
        qa_ids.add(row['id'])
        if not row['record_ids'] or any(source not in ids for source in row['record_ids']):
            raise ValueError(f'Unknown QA provenance: {row["id"]}')
        question = row['question'].casefold()
        if question in answers and answers[question] != row['answer']:
            raise ValueError(f'Conflicting deterministic answers: {row["question"]}')
        answers[question] = row['answer']
