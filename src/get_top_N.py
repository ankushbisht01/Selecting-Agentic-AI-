import numpy as np
from src.get_embedding import build_embeddings_index

def retrieve_topN(index_obj, query, topN=200):
    model = index_obj["model"]
    q_emb = model.encode([query], normalize_embeddings=True)[0].astype('float32')
    D, I = index_obj["index"].search(np.array([q_emb]), topN)
    scores = D[0].tolist()
    idxs = I[0].tolist()
    results = []
    for sc, idx in zip(scores, idxs):
        eid = index_obj["entity_to_id"][idx]
        etype = index_obj["entity_types"][idx]
        results.append((eid, etype, sc))
    return results