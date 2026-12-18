"""Fine-tune a separate causal LM on reflection answers, without executive weights."""
import argparse
import hashlib
import json
import math
import random
from collections.abc import Mapping
from pathlib import Path

import torch


MEMORY_SYSTEM = ('Answer questions about original Game Boy Pokémon Red using only knowledge you know. '
                 'If you do not know the answer, say so. Be concise.')


def encode_example(tokenizer, question, answer, max_length):
    messages = [{'role': 'system', 'content': MEMORY_SYSTEM}, {'role': 'user', 'content': question}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages + [{'role': 'assistant', 'content': answer}],
                                         tokenize=True, add_generation_prompt=False)
    if isinstance(prefix, Mapping):
        prefix = prefix['input_ids']
    if isinstance(full, Mapping):
        full = full['input_ids']
    if hasattr(prefix, 'tolist'):
        prefix = prefix.tolist()
    if hasattr(full, 'tolist'):
        full = full.tolist()
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError('Tokenizer chat template does not preserve the assistant prompt prefix')
    if len(full) > max_length:
        raise ValueError('Reflection exceeds --max-length; increase it or revise the example')
    return {'input_ids': torch.tensor([full], dtype=torch.long),
            'labels': torch.tensor([[-100] * len(prefix) + full[len(prefix):]], dtype=torch.long)}


def load_examples(path):
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get('question'), str) or not row['question'].strip() or not isinstance(row.get('answer'), str) or not row['answer'].strip():
            raise ValueError(f'Invalid question/answer at line {number}')
        rows.append((row['question'].strip(), row['answer'].strip()))
    if not rows:
        raise ValueError('No training examples')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--base-model', required=True, help='Local HF causal model directory or cached model ID')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--save-epochs', type=int, nargs='+', default=[],
                        help='Save inference checkpoints at selected epochs of this one training trajectory')
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--max-length', type=int, default=1024)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--dtype', choices=('float32', 'bfloat16'), default='float32',
                        help='Model and optimizer precision; bfloat16 requires a supported CUDA GPU')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--allow-download', action='store_true', help='Allow Hugging Face to download the base model')
    args = parser.parse_args()
    if args.epochs < 1 or args.max_length < 2 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('epochs, max-length and learning-rate must be positive')
    if len(set(args.save_epochs)) != len(args.save_epochs) or any(epoch < 1 or epoch > args.epochs for epoch in args.save_epochs):
        parser.error('--save-epochs must contain distinct epochs between 1 and --epochs')
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; use --device cpu or configure CUDA')
    if args.dtype == 'bfloat16' and (args.device != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('bfloat16 requires a CUDA GPU with bfloat16 support')
    from transformers import AutoModelForCausalLM, AutoTokenizer
    examples = load_examples(args.dataset)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=not args.allow_download)
    encoded = [encode_example(tokenizer, q, a, args.max_length) for q, a in examples]
    torch.manual_seed(args.seed)
    randomizer = random.Random(args.seed)
    dtype = torch.bfloat16 if args.dtype == 'bfloat16' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.base_model, local_files_only=not args.allow_download,
                                                  dtype=dtype)
    model.to(args.device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    losses = []
    dataset_sha256 = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    if args.save_epochs:
        args.output.mkdir(parents=True, exist_ok=False)

    def manifest_for(epochs):
        return {'format': 'pokemon-memo-v1', 'base_model': args.base_model,
                'dataset_sha256': dataset_sha256,
                'examples': len(examples), 'epochs': epochs, 'learning_rate': args.learning_rate,
                'max_length': args.max_length, 'seed': args.seed, 'dtype': args.dtype,
                'mean_loss_by_epoch': losses[:epochs],
                'training': 'full supervised fine-tuning; answer-token loss only',
                'limitations': ['Generated reflections require factual review.',
                                'This checkpoint is not evaluated merely because training completed.',
                                'Optimizer and RNG state are not stored; exact training resumption is unsupported.']}

    def save_checkpoint(path, epochs):
        path.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(path)
        tokenizer.save_pretrained(path)
        (path / 'memo_manifest.json').write_text(json.dumps(manifest_for(epochs), indent=2) + '\n')

    for epoch in range(args.epochs):
        order = list(range(len(encoded)))
        randomizer.shuffle(order)
        total = 0.0
        for index in order:
            batch = {key: value.to(args.device) for key, value in encoded[index].items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
        losses.append(total / len(order))
        print(f'Epoch {epoch + 1}/{args.epochs}: mean answer loss {losses[-1]:.4f}', flush=True)
        if epoch + 1 in args.save_epochs:
            save_checkpoint(args.output / f'epoch-{epoch + 1:02d}', epoch + 1)
    if not args.save_epochs:
        args.output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    (args.output / 'memo_manifest.json').write_text(json.dumps(manifest_for(args.epochs), indent=2) + '\n')


if __name__ == '__main__':
    main()
