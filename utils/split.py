import re
def split_numbered_steps(steps_str):
    if not steps_str:
        return []
    parts = re.split(r'\n\s*(?:\d+\.\s*)', steps_str.strip())
    return [p.strip() for p in parts if p.strip()]