
from config.config import ANNOT_PATH , TOOLS_META_PATH , EMBED_MODEL , K, N
from src.build_catalog import build_catalog
from src.get_embedding import build_embeddings_index
from src.get_top_N import retrieve_topN
from src.tool_to_agent import tool_to_agent_topk
from tqdm import tqdm


def main():
    if not ANNOT_PATH.exists():
        print("Error: data/annotated_data/all_annotations.json not found at", ANNOT_PATH)
        return

    CT, CA, tasks = build_catalog(ANNOT_PATH, tools_meta_path=TOOLS_META_PATH, fallback_strategy="per_task")
    print("Built catalog: agents=%d, tools=%d, tasks=%d" % (len(CA), len(CT), len(tasks)))

    idx_obj = build_embeddings_index(CT, CA, model_name=EMBED_MODEL)

    for task in tqdm(tasks, desc="Eval tasks"):
        for step in task["steps"]:
            q = step["step_description"]
            # heuristic gold agents: find tools with names mentioned in step text
            gold_agents = set()
            for tname, tmeta in CT.items():
                if tname.lower() in q.lower():
                    gold_agents.add(tmeta["agent_id"])
            # fallback: if no direct mention, use task-level tools_list
            if not gold_agents:
                for tname in task.get("tools_list", []):
                    if tname in CT:
                        gold_agents.add(CT[tname]["agent_id"])

            preds = tool_to_agent_topk(q, idx_obj, CT, CA, K=K, N=N)
            
    
    print("\nExamples:")
    for task in tasks[:5]:
        print("TASK:", task["task_id"], "| Q:", task["question"][:120])
        for step in task["steps"]:
            q = step["step_description"]
            preds = tool_to_agent_topk(q, idx_obj, CT, CA, K=K, N=100)
            print(" STEP:", step["step_id"], "|", q)
            print("  -> Pred Agents:", preds)
        print("-" * 60)

if __name__ == "__main__":
    main()