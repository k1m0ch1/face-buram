#!/usr/bin/env bash
# One-shot status snapshot of the agent loop.
cd "$(dirname "$0")/.."
echo "loop running: $(ps -ef | grep -c '[l]oop.sh')"
echo "--- loop log"; grep -aE "ROUND|>>>|<<<|findings-1:|✅|⚠" .agent-logs-loop.out | tail -6 | sed -E "s/\[[0-9:]+\] //"
echo "--- last commits"; git --no-pager log --format='%h %ar %s' -4
echo "--- findings-1: $(grep -c '^- \[ \]' findings-1.md 2>/dev/null) items | findings-2: $(grep -c '^- \[ \]' findings-2.md 2>/dev/null) items"
echo "--- issues open: $(gh issue list --state open --json number --jq length) | closed: $(gh issue list --state closed --limit 200 --json number --jq length)"
L=$(ls -t .agent-logs/*.jsonl 2>/dev/null | head -1); [ -n "$L" ] && echo "--- live: $L $(stat -c %s "$L")B, tool calls: $(grep -c '"tool_execution_start"' "$L"), last tool: $(grep -o '"toolName":"[a-z_]*"' "$L" | tail -1)"
