from src.get_embedding import build_embeddings_index
from src.get_top_N import retrieve_topN
from config.config import K, N

def tool_to_agent_topk(q, index_obj, CT, CA, K=K, N=N):
    ranked = retrieve_topN(index_obj, q, topN=N)  # list of (eid, type, score)
    agents = []
    seen = set()
    for eid, etype, score in ranked:
        if etype == "agent":
            a = eid
        else:  # tool
            # map to owner via CT
            t = CT.get(eid)
            if t is None:
                continue
            a = t.get("agent_id")
            if a is None:
                continue
        if a not in seen:
            seen.add(a)
            # optional: include score of first supporting entity
            agents.append((a, score))
            if len(agents) >= K:
                break
    return agents