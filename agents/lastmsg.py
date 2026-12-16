"""Print the final assistant text from a pi --mode json log (or a progress summary)."""
import json, sys
last, tools = "", 0
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    try: e = json.loads(line)
    except Exception: continue
    if e.get("type") == "tool_execution_start": tools += 1
    m = e.get("message") or {}
    if e.get("type") == "message_end" and m.get("role") == "assistant":
        txt = "".join(c.get("text", "") for c in m.get("content", []) if isinstance(c, dict) and c.get("type") == "text")
        if txt.strip(): last = txt
print(f"(tool calls: {tools})"); print(last[-3000:])
