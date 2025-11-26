
from config.config import EMBED_MODEL , EMB_BATCH
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


def build_embeddings_index(CT, CA, model_name=EMBED_MODEL):
    entity_list = []
    entity_texts = []
    entity_types = []  
    entity_to_id = []

    for aid, a in CA.items():
        entity_list.append(aid)
        entity_texts.append(a.get("agent_text", a.get("agent_name","")))
        entity_types.append("agent")
        entity_to_id.append(aid)

    for tid, t in CT.items():
        entity_list.append(tid)
        entity_texts.append(t.get("tool_text", t.get("tool_name","")))
        entity_types.append("tool")
        entity_to_id.append(tid)

    print(f"Embedding {len(entity_texts)} entities using {model_name} ...")
    model = SentenceTransformer(model_name)
    embs = model.encode(entity_texts, batch_size=EMB_BATCH, show_progress_bar=True, normalize_embeddings=True)
    d = embs.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(np.array(embs).astype('float32'))
    return {
        "index": index,
        "embeddings": embs,
        "entity_list": entity_list,
        "entity_texts": entity_texts,
        "entity_types": entity_types,
        "entity_to_id": entity_to_id,
        "model": model
    }