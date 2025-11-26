"""
Fast inference - loads pre-built state from cache.
Run build_index.py first to create the cache.
"""
import pickle
import pathlib
import numpy as np
from config.config import EMBED_MODEL, K, N
from sentence_transformers import SentenceTransformer

CACHE_PATH = pathlib.Path("cache/state.pkl")

# Load state once at import time
_state = None
_model = None


def _load():
    global _state, _model
    if _state is None:
        if not CACHE_PATH.exists():
            raise FileNotFoundError("Run 'python build_index.py' first to build cache")
        with open(CACHE_PATH, "rb") as f:
            _state = pickle.load(f)
        _model = SentenceTransformer(EMBED_MODEL)
    return _state, _model


def suggest_agents(task: str, top_k: int = K):
    """Suggest agents for a task. Returns list of {agent_id, agent_name, score, tools}."""
    state, model = _load()
    
    # Encode query
    q_emb = model.encode([task], normalize_embeddings=True)[0].astype('float32')
    
    # Search index
    D, I = state["index"].search(np.array([q_emb]), N)
    
    # Map to agents
    CT, CA = state["CT"], state["CA"]
    seen = set()
    results = []
    
    for score, idx in zip(D[0], I[0]):
        eid = state["entity_to_id"][idx]
        etype = state["entity_types"][idx]
        
        agent_id = eid if etype == "agent" else CT.get(eid, {}).get("agent_id")
        if agent_id and agent_id not in seen:
            seen.add(agent_id)
            agent = CA.get(agent_id, {})
            results.append({
                "agent_id": agent_id,
                "agent_name": agent.get("agent_name", agent_id),
                "score": round(float(score), 4),
                "tools": agent.get("tools", [])
            })
            if len(results) >= top_k:
                break
    
    return results


if __name__ == "__main__":
    task = input("Enter task: ")
    for a in suggest_agents(task):
        print(a)
        print(f"  {a['agent_name']} (score: {a['score']})")
        print(f"    Tools: {', '.join(a['tools'])}\n")
        break
