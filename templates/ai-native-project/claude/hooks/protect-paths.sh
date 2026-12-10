#!/usr/bin/env bash
# PreToolUse guardrail: block edits to protected paths.
#   - data/raw/**   raw inputs are immutable; derive new files in data/processed/
#   - .env*         secrets never get written by the agent
#   - tests/**      only while .claude/LOCK_TESTS exists (fix the code, not the test)
# Exit 2 blocks the action and sends the message on stderr back to Claude.
set -euo pipefail

input=$(cat)
path=$(printf '%s' "$input" | python3 -c 'import json,sys; t=json.load(sys.stdin).get("tool_input",{}); print(t.get("file_path") or t.get("notebook_path") or "")')
[ -z "$path" ] && exit 0

root="${CLAUDE_PROJECT_DIR:-$(pwd)}"
rel="${path#"$root"/}"

case "$rel" in
  data/raw/*)
    echo "Blocked: data/raw/ is immutable. Write derived data to data/processed/ via code instead." >&2
    exit 2 ;;
  .env|.env.*)
    [ "$rel" = ".env.example" ] && exit 0
    echo "Blocked: .env files hold secrets and are edited by hand only. Update .env.example instead." >&2
    exit 2 ;;
  tests/*)
    if [ -f "$root/.claude/LOCK_TESTS" ]; then
      echo "Blocked: tests are locked for this fix (.claude/LOCK_TESTS exists). Make the failing test pass by changing the code. Ask the user to remove the lock if the test itself is wrong." >&2
      exit 2
    fi ;;
esac
exit 0
