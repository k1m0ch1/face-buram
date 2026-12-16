#!/usr/bin/env bash
# face-buram agent loop: builder -> (tech eval + user eval) -> repeat until both findings files are empty.
set -u
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"   # rustup GNU toolchain; MSVC rust on PATH breaks linking in git-bash
mkdir -p .agent-logs
export CLOUDFLARE_ACCOUNT_ID=112032d213d30ee5c87061e4923c60d3
MAX_ROUNDS=${MAX_ROUNDS:-12}

run_agent () { # name model promptfile
  local name=$1 model=$2 prompt=$3 log=".agent-logs/$(date +%H%M%S)-$1.jsonl"
  echo "[$(date +%T)] >>> $name ($model) log=$log"
  # json mode streams every tool call/message live -> log grows continuously (heartbeat for watchers)
  timeout "${AGENT_TIMEOUT:-14400}" pi -p --mode json --provider lawak --model "$model" --thinking high --no-session      "$(cat "$prompt")" > "$log" 2>&1
  local rc=$?
  echo "[$(date +%T)] <<< $name done (exit $rc)"
  python agents/lastmsg.py "$log" | tail -15
}

is_empty () { [ ! -s "$1" ] || ! grep -q '[^[:space:]]' "$1"; }

for round in $(seq 1 "$MAX_ROUNDS"); do
  echo "================ ROUND $round ================"
  git pull -q --rebase
  run_agent builder cc/claude-sonnet-5-5 agents/builder.md
  git pull -q --rebase
  # milestones must be done before evaluation can pass
  open_ms=$(gh issue list -l milestone --state open --json number --jq length)
  run_agent eval-tech cc/claude-opus-5-5 agents/eval-tech.md
  git pull -q --rebase
  run_agent eval-user cc/claude-opus-5-5 agents/eval-user.md
  git pull -q --rebase
  if is_empty findings-1.md && is_empty findings-2.md && [ "$open_ms" = "0" ]; then
    echo "✅ Both findings files empty and all milestones closed after round $round. Stopping."
    exit 0
  fi
  echo "findings-1: $(grep -c '^- \[ \]' findings-1.md 2>/dev/null) | findings-2: $(grep -c '^- \[ \]' findings-2.md 2>/dev/null) | open milestones: $open_ms"
done
echo "⚠ reached MAX_ROUNDS=$MAX_ROUNDS without convergence"; exit 1
