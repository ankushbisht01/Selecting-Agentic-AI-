import json 
import re

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def split_numbered_steps(steps_str):
    if not steps_str:
        return []
    parts = re.split(r'\n\s*(?:\d+\.\s*)', steps_str.strip())
    return [p.strip() for p in parts if p.strip()]

def parse_tools_list(tools_str):
    if not tools_str:
        return []
    lines = [ln.strip() for ln in tools_str.splitlines() if ln.strip()]
    names = [re.sub(r'^\d+\.\s*', '', ln).strip() for ln in lines]
    return names


def build_catalog(annot_path, tools_meta_path=None, fallback_strategy="per_task"):
    """
    Returns:
      CT: dict tool_id -> {tool_id, name, text, agent_id}
      CA: dict agent_id -> {agent_id, name, text, tools: []}
      tasks: list of {task_id, question, steps: [{step_id, step_description, ground_truth_agents}]}
    """
    raw = load_json(annot_path)
    CT = {}
    CA = {}
    tasks = []

    # Optional: load tools metadata to enrich descriptions
    tools_meta = {}
    if tools_meta_path and tools_meta_path.exists():
        try:
            tools_meta = load_json(tools_meta_path)
            # tools_meta format may vary; try to index by tool name
            # this is exploratory; adjust mapping as needed.
        except Exception as e:
            print("Warning: failed loading tools metadata:", e)
            tools_meta = {}

    for rec in raw:
        tid = rec.get("task_id") or rec.get("id")
        q = rec.get("Question","").strip()
        ann = rec.get("Annotator Metadata", {}) or {}
        steps_str = ann.get("Steps", "")
        tools_str = ann.get("Tools", "")
        steps = split_numbered_steps(steps_str)
        tool_names = parse_tools_list(tools_str)

        # fallback agent decision:
        # per_task: create one agent per task category/task and assign all tools to it
        # one_agent_per_tool: create unique agent per tool
        # prefer real agent info if tools_meta provides 'service' or 'agent' key (not guaranteed)
        if fallback_strategy == "per_task":
            agent_id = f"agent_{tid}"
            CA.setdefault(agent_id, {
                "agent_id": agent_id,
                "agent_name": f"Agent for {tid}",
                "agent_text": f"Auto-generated agent for task {tid}",
                "tools": []
            })
            for tn in tool_names:
                # enrich description if present in tools_meta
                ttext = tn
                meta = tools_meta.get(tn) if isinstance(tools_meta, dict) else None
                if meta and isinstance(meta, dict):
                    # try assemble a text blob
                    ttext = ". ".join([meta.get("name",""), meta.get("description","")]).strip()
                CT.setdefault(tn, {
                    "tool_id": tn,
                    "tool_name": tn,
                    "tool_text": ttext,
                    "agent_id": agent_id
                })
                CA[agent_id]["tools"].append(tn)

        elif fallback_strategy == "one_agent_per_tool":
            for tn in tool_names:
                agent_id = f"agent_{tn}"
                CA.setdefault(agent_id, {
                    "agent_id": agent_id,
                    "agent_name": f"Agent for {tn}",
                    "agent_text": f"Auto-generated agent owning tool {tn}",
                    "tools": [tn]
                })
                ttext = tn
                meta = tools_meta.get(tn) if isinstance(tools_meta, dict) else None
                if meta and isinstance(meta, dict):
                    ttext = ". ".join([meta.get("name",""), meta.get("description","")]).strip()
                CT.setdefault(tn, {
                    "tool_id": tn,
                    "tool_name": tn,
                    "tool_text": ttext,
                    "agent_id": agent_id
                })

        # build step objects; annotated_data may have relevant_agents but HF mirror often lacks it
        step_objs = []
        # If dataset provided ground-truth agents inside step, try to use them
        # (This implementation leaves them empty for evaluation unless available.)
        for i, s in enumerate(steps, start=1):
            # some entries might include explicit relevant_agents; adapt if present
            step_objs.append({
                "step_id": i,
                "step_description": s,
                "relevant_tools": [],    # left empty in this HF mirror
                "relevant_agents": []    # left empty unless present
            })

        tasks.append({
            "task_id": tid,
            "question": q,
            "steps": step_objs,
            "tools_list": tool_names
        })

    return CT, CA, tasks
