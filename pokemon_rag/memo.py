"""MeMo-inspired executive/memory protocol, without retrieval at inference."""
import json
import time
from collections.abc import Mapping
from pathlib import Path

import requests
import torch
from pydantic import BaseModel, ConfigDict

from pokemon_rag.memo_train import MEMORY_SYSTEM
from pokemon_rag.planner import PokemonPlanner


class Questions(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    questions: list[str]


class MemoryModel:
    """Load a locally trained, dedicated memory checkpoint once per instance."""
    def __init__(self, path, device='cpu', max_new_tokens=128):
        self.path = Path(path).resolve(strict=True)
        manifest = json.loads((self.path / 'memo_manifest.json').read_text())
        if manifest.get('format') != 'pokemon-memo-v1':
            raise ValueError('Not a trained Pokémon memory checkpoint')
        self._load(manifest, device, max_new_tokens)

    def _load(self, manifest, device, max_new_tokens):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable')
        if max_new_tokens < 1:
            raise ValueError('max_new_tokens must be positive')
        self.manifest, self.device, self.max_new_tokens = manifest, device, max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(self.path, local_files_only=True).to(device)
        self.model.eval()

    def answer(self, question):
        if not isinstance(question, str) or not question.strip():
            raise ValueError('Memory question must be nonempty')
        messages = [{'role': 'system', 'content': MEMORY_SYSTEM}, {'role': 'user', 'content': question}]
        inputs = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_tensors='pt')
        if isinstance(inputs, Mapping):
            inputs = inputs['input_ids']
        inputs = inputs.to(self.device)
        with torch.no_grad():
            output = self.model.generate(inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                         pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(output[0, inputs.shape[-1]:], skip_special_tokens=True).strip()


class UntunedMemoryModel(MemoryModel):
    """Explicit local base-model control using the identical memory prompt/decoding.

    Refuse checkpoints bearing the project's training manifest. Callers still
    must verify and pin the base weights' provenance; absence of a manifest alone
    cannot prove that arbitrary weights are untuned.
    """
    def __init__(self, path, device='cpu', max_new_tokens=128):
        self.path = Path(path).resolve(strict=True)
        if (self.path / 'memo_manifest.json').exists():
            raise ValueError('Untuned control cannot load a MeMo training checkpoint')
        self._load({'format': 'untuned-local-base', 'source': str(self.path),
                    'provenance': 'caller must verify and hash base weights'}, device, max_new_tokens)


class MemoPlanner:
    """Ask atomic questions, then follow-ups, then request a structured goal."""
    def __init__(self, memory, executive=None, questions_per_stage=3):
        if not 1 <= questions_per_stage <= 6:
            raise ValueError('questions_per_stage must be between 1 and 6')
        self.memory = memory
        self.executive = executive or PokemonPlanner()
        self.questions_per_stage = questions_per_stage

    def questions(self, state, objective, stage, prior):
        instruction = ('Write atomic questions about the state, local progression, and prerequisites.'
                       if stage == 'grounding' else
                       'Identify the likely relevant entity or place and ask targeted follow-up questions. '
                       'If nothing useful remains to ask, return an empty list.')
        response = requests.post(self.executive.url, timeout=self.executive.timeout, json={
            'model': self.executive.model, 'messages': [
                {'role': 'system', 'content': 'You are a Pokémon Red planner asking a separate memory model. '
                 'Ask concise factual questions; do not assume the memory answers are correct. Return JSON.'},
                {'role': 'user', 'content': json.dumps({'state': state, 'objective': objective,
                    'stage': stage, 'instruction': instruction, 'prior_memory_answers': prior}, ensure_ascii=False)}],
            'format': Questions.model_json_schema(), 'stream': False, 'think': False,
            'options': {'temperature': 0}})
        response.raise_for_status()
        generated = Questions.model_validate_json(response.json()['message']['content']).questions
        result, seen = [], set()
        for question in generated:
            question = question.strip()
            if question and len(question) <= 500 and question.casefold() not in seen:
                result.append(question)
                seen.add(question.casefold())
            if len(result) == self.questions_per_stage:
                break
        return result

    def generate(self, state, objective):
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError('Objective must be nonempty')
        started = time.perf_counter()
        documents, trace = [], []
        for stage in ('grounding', 'follow_up'):
            questions = self.questions(state, objective, stage, trace)
            for question in questions:
                answer = self.memory.answer(question).strip()
                trace.append({'stage': stage, 'question': question, 'answer': answer})
                if answer:
                    documents.append({'id': f'memory_{len(documents) + 1}',
                                      'section': f'Unverified memory answer ({stage})',
                                      'text': f'Question: {question}\nAnswer: {answer}'})
            if not documents:
                raise ValueError('Memory model produced no usable answers')
        result = self.executive.generate(state, objective, documents, context_kind='memory')
        return {'state': state, 'objective': objective, 'knowledge_backend': 'memo',
                'memory_trace': trace, 'documents': documents, 'source_grounding_verified': False,
                'total_latency_seconds': time.perf_counter() - started, **result}
