"""Controlled exact-question overfit diagnostic; never a gameplay launch gate."""
import argparse
import hashlib
import json
import math
import random
import time
from collections.abc import Mapping
from pathlib import Path

import torch

from pokemon_rag.memo_train import MEMORY_SYSTEM, encode_example

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def append(path, value):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def questions(facts, unseen, old_cases):
    rows = []
    for fact in facts:
        rows.append({'id': fact['id'], 'category': 'exact_training_question', 'question': fact['question'],
                     'reference_answer': fact['answer'], 'source_ids': fact['source_ids']})
        rows.append({'id': fact['id'], 'category': 'paraphrase', 'question': fact['paraphrase'],
                     'reference_answer': fact['answer'], 'source_ids': fact['source_ids']})
    rows += [{'id': row['id'], 'category': row['kind'], 'question': row['question'],
              'reference_answer': row['reference_answer'], 'source_ids': row['source_ids']} for row in unseen]
    rows += [{'id': row['id'], 'category': 'old_development_question', 'question': row['query'],
              'reference_answer': None, 'source_ids': []} for row in old_cases]
    train = {row['question'].strip().casefold() for row in rows if row['category'] == 'exact_training_question'}
    heldout = {row['question'].strip().casefold() for row in rows if row['category'] != 'exact_training_question'}
    if len(train) != len(facts) or train & heldout:
        raise ValueError('Exact training questions must be distinct and separate from other categories')
    if not 16 <= len(facts) <= 32 or not unseen:
        raise ValueError('Expected 16–32 verified training facts and independent questions')
    return rows


def predict(model, tokenizer, device, question, max_new_tokens):
    messages = [{'role': 'system', 'content': MEMORY_SYSTEM}, {'role': 'user', 'content': question}]
    tokens = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors='pt')
    if isinstance(tokens, Mapping):
        tokens = tokens['input_ids']
    tokens = tokens.to(device)
    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(tokens, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    if device == 'cuda':
        torch.cuda.synchronize()
    answer = tokenizer.decode(output[0, tokens.shape[-1]:], skip_special_tokens=True).strip()
    return answer, time.perf_counter() - started


def evaluate(model, tokenizer, device, rows, output, epoch, max_new_tokens):
    model.eval()
    for row in rows:
        answer, elapsed = predict(model, tokenizer, device, row['question'], max_new_tokens)
        reference = row['reference_answer']
        append(output / 'answers.jsonl', {'epoch': epoch, **row, 'answer': answer,
            'strict_text_match': (answer.strip().casefold() == reference.strip().casefold()) if reference else None,
            'latency_seconds': elapsed, 'human_score': None, 'hallucination': None,
            'appropriate_abstention': None})
    print(f'[Diagnostic] Epoch {epoch}: recorded {len(rows)} answers; factual review is pending.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base-model', type=Path, required=True)
    parser.add_argument('--facts', type=Path, default=ROOT / 'research/memo_overfit/verified_facts.jsonl')
    parser.add_argument('--unseen', type=Path, default=ROOT / 'research/memo_overfit/unseen_questions.jsonl')
    parser.add_argument('--old-cases', type=Path, default=ROOT / 'pokemon_rag/evaluation_cases.json')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--max-length', type=int, default=1024)
    parser.add_argument('--max-new-tokens', type=int, default=48)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--dtype', choices=('bfloat16', 'float32'), default='bfloat16')
    args = parser.parse_args()
    if args.epochs < 1 or args.max_length < 2 or args.max_new_tokens < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('Invalid training settings')
    if args.dtype == 'bfloat16' and (args.device != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('bfloat16 requires a supported CUDA GPU')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    out, base = args.output.resolve(), args.base_model.resolve(strict=True)
    if out.exists():
        raise FileExistsError(out)
    facts, unseen = read_jsonl(args.facts), read_jsonl(args.unseen)
    old_data = json.loads(args.old_cases.read_text())
    old_cases = old_data['cases'] if isinstance(old_data, dict) else old_data
    rows = questions(facts, unseen, old_cases)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    randomizer = random.Random(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    encoded = [encode_example(tokenizer, row['question'], row['answer'], args.max_length) for row in facts]
    dtype = torch.bfloat16 if args.dtype == 'bfloat16' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, local_files_only=True).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    chosen_name, chosen = next((name, parameter) for name, parameter in model.named_parameters()
                               if 'self_attn.q_proj.weight' in name)
    out.mkdir(parents=True)
    config = {'base_model': str(base), 'facts_sha256': hashlib.sha256(args.facts.read_bytes()).hexdigest(),
        'unseen_sha256': hashlib.sha256(args.unseen.read_bytes()).hexdigest(), 'examples': len(facts),
        'epochs': args.epochs, 'learning_rate': args.learning_rate, 'dtype': args.dtype,
        'optimizer': 'torch.optim.AdamW on model parameters', 'seed': args.seed,
        'eval_epochs': sorted({0, 1, 3, 5, args.epochs} & set(range(args.epochs + 1))),
        'checkpoint_epochs': list(range(1, args.epochs + 1)),
        'diagnostic_parameter': chosen_name,
        'notes': ['The training-question results are intentionally in-sample.',
                  'Old comparison questions are development data, not a future independent launch gate.',
                  'Strict string equality is not semantic accuracy; all factual scores require review.',
                  'Generated facts and game knowledge are not validated by low training loss.']}
    (out / 'protocol.json').write_text(json.dumps(config, indent=2) + '\n')
    print('[Diagnostic] Starting baseline and controlled training:', json.dumps(config), flush=True)
    evaluate(model, tokenizer, args.device, rows, out, 0, args.max_new_tokens)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(encoded)))
        randomizer.shuffle(order)
        losses, gradients, changed_fraction, delta_l2, opt_dtypes = [], [], None, None, None
        for batch_index, index in enumerate(order):
            batch = {key: value.to(args.device) for key, value in encoded[index].items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                raise ValueError('Non-finite gradient norm')
            before = chosen.detach().clone() if batch_index == 0 else None
            optimizer.step()
            if batch_index == 0:
                difference = chosen.detach().float() - before.float()
                changed_fraction = float((difference != 0).float().mean().item())
                delta_l2 = float(torch.linalg.vector_norm(difference).item())
                opt_dtypes = {key: str(value.dtype) for key, value in optimizer.state[chosen].items()
                              if isinstance(value, torch.Tensor)}
                del before, difference
            losses.append(float(loss.detach()))
            gradients.append(float(grad_norm.detach()))
        stats = {'epoch': epoch, 'updates': epoch * len(facts), 'mean_loss': sum(losses) / len(losses),
                 'mean_gradient_norm_before_clip': sum(gradients) / len(gradients),
                 'min_gradient_norm_before_clip': min(gradients), 'max_gradient_norm_before_clip': max(gradients),
                 'sample_parameter_change_l2_first_update': delta_l2,
                 'sample_parameter_changed_fraction_first_update': changed_fraction,
                 'optimizer_state_dtypes': opt_dtypes}
        append(out / 'training.jsonl', stats)
        print('[Diagnostic]', json.dumps(stats), flush=True)
        checkpoint = out / f'epoch-{epoch:02d}'
        checkpoint.mkdir()
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        (checkpoint / 'memo_manifest.json').write_text(json.dumps({'format': 'pokemon-memo-v1',
            'base_model': str(base), 'epoch': epoch, 'dtype': args.dtype,
            'dataset_sha256': config['facts_sha256'], 'purpose': 'overfit diagnostic, not gameplay validated'},
            indent=2) + '\n')
        if epoch in config['eval_epochs']:
            evaluate(model, tokenizer, args.device, rows, out, epoch, args.max_new_tokens)
    (out / 'complete.json').write_text(json.dumps({'epochs': args.epochs, 'examples': len(facts),
        'updates': args.epochs * len(facts), 'human_review_required': True}, indent=2) + '\n')
    print('[Diagnostic] Completed. Inspect answers and optimizer diagnostics before drawing conclusions.', flush=True)


if __name__ == '__main__':
    main()
