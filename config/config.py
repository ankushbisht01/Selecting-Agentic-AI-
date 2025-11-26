import pathlib
REPO_ROOT = pathlib.Path(".") 
ANNOT_PATH = REPO_ROOT/"data"/"all_annotations.json"
TOOLS_META_PATH = REPO_ROOT/"data"/"tools.json"
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
EMB_BATCH = 64
EMBED_DIM = 768   
K = 5
N = 200           