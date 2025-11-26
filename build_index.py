"""
Run this once to build and save all state for fast inference.
Usage: python build_index.py
"""
import pickle
import pathlib
from config.config import ANNOT_PATH, TOOLS_META_PATH, EMBED_MODEL
from src.build_catalog import build_catalog
from src.get_embedding import build_embeddings_index

CACHE_PATH = pathlib.Path("cache/state.pkl")


def build_and_save():
    CACHE_PATH.parent.mkdir(exist_ok=True)
    
    print("Building catalog...")
    CT, CA, tasks = build_catalog(ANNOT_PATH, tools_meta_path=TOOLS_META_PATH, fallback_strategy="per_task")
    print(f"Catalog: agents={len(CA)}, tools={len(CT)}")
    
    print("Building embeddings index...")
    idx_obj = build_embeddings_index(CT, CA, model_name=EMBED_MODEL)
    
    # Save everything (exclude model - will reload at inference)
    state = {
        "CT": CT,
        "CA": CA,
        "index": idx_obj["index"],
        "entity_list": idx_obj["entity_list"],
        "entity_types": idx_obj["entity_types"],
        "entity_to_id": idx_obj["entity_to_id"],
    }
    
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(state, f)
    
    print(f"Saved to {CACHE_PATH}")


if __name__ == "__main__":
    build_and_save()
