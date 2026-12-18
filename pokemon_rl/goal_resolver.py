"""Resolve supported planner goals to explicit game map identifiers."""

from pokemon_game.value_function import normalize_map_name

ALIASES = {
    "VIRIDIAN_POKÉ_MART": "VIRIDIAN_MART",
    "VIRIDIAN_POKE_MART": "VIRIDIAN_MART",
    "VIRIDIAN_POKÉMON_CENTER": "VIRIDIAN_POKECENTER",
    "VIRIDIAN_POKEMON_CENTER": "VIRIDIAN_POKECENTER",
    "PEWTER_POKÉMON_CENTER": "PEWTER_POKECENTER",
    "PEWTER_POKEMON_CENTER": "PEWTER_POKECENTER",
}


def resolve_goal(goal, lookups):
    if goal.get("goal_type") != "REACH_LOCATION":
        raise ValueError(f"Unsupported goal type: {goal.get('goal_type')}")
    target = goal.get("target")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("Location target must be a nonempty string")
    name = normalize_map_name(target)
    name = ALIASES.get(name, name)
    if name not in lookups["maps"]:
        raise ValueError(f"Unknown location: {target}")
    return lookups["maps"][name]["id"]


def plan_goal(state, objective, index_path, backend='memo', memory_path=None, memory_device='cpu', rag_retrieval='dense'):
    """Use either traditional RAG or a separate trained memory model."""
    from pokemon_rag.planner import PokemonPlanner
    if backend == 'memo':
        if memory_path is None:
            raise ValueError('MeMo requires --memory-model pointing to a trained memory checkpoint')
        from pokemon_rag.memo import MemoryModel, MemoPlanner
        return MemoPlanner(MemoryModel(memory_path, device=memory_device)).generate(state, objective)
    if backend != 'rag':
        raise ValueError(f'Unknown knowledge backend: {backend}')
    from pokemon_rag.retrieval_experiments import retrieve_context
    from pokemon_rag.retriever import PokemonRetriever

    retriever = PokemonRetriever(index_path)
    if rag_retrieval == 'hybrid':
        from pathlib import Path
        from pokemon_rag.knowledge.hybrid import HybridRetriever
        retriever = HybridRetriever(retriever, Path(index_path) / 'canonical.jsonl')
    elif rag_retrieval != 'dense':
        raise ValueError(f'Unknown RAG retrieval method: {rag_retrieval}')
    documents = retrieve_context(retriever, state, objective, "multi")
    if not documents:
        raise ValueError("No eligible walkthrough context retrieved")
    result = PokemonPlanner(retriever=retriever).generate(state, objective, documents)
    return {"state": state, "objective": objective, "knowledge_backend": "rag", "rag_retrieval": rag_retrieval,
            "documents": documents, **result}
