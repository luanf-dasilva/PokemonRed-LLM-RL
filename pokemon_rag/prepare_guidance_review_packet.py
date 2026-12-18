"""Prepare unapproved executive cases for an independent human reviewer."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def normalize(text):return ' '.join(text.casefold().split())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cases',required=True,type=Path)
    p.add_argument('--memory-training',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();cases=json.loads(args.cases.read_text());training=[]
    for line in args.memory_training.read_text().splitlines():
        row=json.loads(line)
        if isinstance(row.get('question'),str):training.append(normalize(row['question']))
    training=set(training);rows=[]
    for case in cases:
        questions=case.get('questions',[])
        rows.append({'case_id':case['id'],'state':case['state'],'objective':case['objective'],
            'questions':questions,'draft_expected':case.get('expected'),
            'exact_question_overlap':[q for q in questions if normalize(q) in training],
            'review':{'reviewed':False,'state_consistent':None,'reference_correct':None,
                'acceptable_canonical_goals':None,'training_paraphrase_overlap_checked':False,'notes':''}})
    packet={'version':'guidance-review-packet-v1','status':'draft_not_independently_reviewed',
        'reviewer':None,'cases_sha256':sha(args.cases),'memory_training_sha256':sha(args.memory_training),
        'exact_overlap_count':sum(len(x['exact_question_overlap']) for x in rows),'cases':rows,
        'instructions':['Independently verify each state, prerequisite, acceptable objective and factual reference.',
            'Review possible paraphrase and topic overlap with memory training; exact-string matching alone is insufficient.',
            'Record reviewer identity and approval only after actual review; do not infer correctness from this packet.',
            'Freeze and hash reviewed cases and attestation before any scored model comparison.']}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(packet,f,indent=2,ensure_ascii=False);f.write('\n')
    print(json.dumps({'cases':len(rows),'exact_overlaps':packet['exact_overlap_count'],'status':packet['status']}))


if __name__=='__main__':main()
