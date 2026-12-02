"""Shared LLM-only and RAG goal selector for event-driven B2 guidance."""
import json
from pathlib import Path
import time

from pokemon_game.executive_goals import planner_goal
from pokemon_rag.retrieval_experiments import retrieve_context


class ExecutiveAbstained(RuntimeError):
    """The executive explicitly declined to select a goal."""


class LlmGoalSelector:
    """Convert structured LLM plans to executable goals; no silent fallback.

    Dependencies are constructed once by the caller and may be shared within a
    process. Use a distinct trace file per worker. Full source grounding and
    goal reachability still require independent review.
    """
    def __init__(self, executive, lookups, objective, *, retriever=None, trace_path=None, retrieval_mode='top4'):
        if not isinstance(objective,str) or not objective.strip():raise ValueError('Objective must be nonempty')
        if retrieval_mode not in ('top4','multi'):raise ValueError('Unknown retrieval mode')
        self.executive,self.lookups,self.objective=executive,lookups,objective
        self.retriever=retriever;self.trace_path=Path(trace_path) if trace_path is not None else None
        self.retrieval_mode=retrieval_mode

    def __call__(self,state,reason):
        started=time.perf_counter();documents=[];result=None
        row={'state':state,'reason':reason,'objective':self.objective,
             'knowledge':f'rag_{self.retrieval_mode}' if self.retriever is not None else 'llm_only'}
        try:
            if self.retriever is not None:
                documents=retrieve_context(self.retriever,state,self.objective,self.retrieval_mode)
                if not documents:raise ValueError('No eligible retrieved context')
            result=self.executive.generate(state,self.objective,documents)
            if not result.get('schema_valid'):raise ValueError('Invalid structured executive response')
            if not result.get('citation_ids_valid'):raise ValueError('Executive cited an unknown source ID')
            proposed=result.get('goal') or {}
            if proposed.get('goal_type')=='INSUFFICIENT_CONTEXT':
                raise ExecutiveAbstained(proposed.get('reason') or 'Executive requested more context')
            if self.retriever is not None and proposed.get('goal_type')!='INSUFFICIENT_CONTEXT' and not result.get('evidence_present'):
                raise ValueError('RAG goal lacks evidence IDs')
            goal=planner_goal(proposed,self.lookups)
            row.update({'accepted':True,'goal':goal})
            return goal
        except Exception as exc:
            row.update({'accepted':False,'error':f'{type(exc).__name__}: {exc}'})
            raise
        finally:
            row.update({'documents':documents,'result':result,'wall_seconds':time.perf_counter()-started})
            if self.trace_path is not None:
                self.trace_path.parent.mkdir(parents=True,exist_ok=True)
                with self.trace_path.open('a',encoding='utf-8') as out:
                    out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
