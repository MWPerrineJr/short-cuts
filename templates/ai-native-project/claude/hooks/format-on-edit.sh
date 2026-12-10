#!/usr/bin/env bash
# PostToolUse: format the file Claude just edited so style drift never builds up.
# Python -> ruff (via uv if available). R -> styler (if installed). Never blocks.
input=$(cat)
path=$(printf '%s' "$input" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("tool_input",{}).get("file_path",""))' 2>/dev/null)
[ -z "$path" ] || [ ! -f "$path" ] && exit 0

case "$path" in
  *.py)
    if command -v uv >/dev/null 2>&1; then
      uv run --quiet ruff check --fix --quiet "$path" >/dev/null 2>&1
      uv run --quiet ruff format --quiet "$path" >/dev/null 2>&1
    elif command -v ruff >/dev/null 2>&1; then
      ruff check --fix --quiet "$path" >/dev/null 2>&1
      ruff format --quiet "$path" >/dev/null 2>&1
    fi ;;
  *.R|*.r)
    if command -v Rscript >/dev/null 2>&1; then
      Rscript -e "if (requireNamespace('styler', quietly=TRUE)) styler::style_file('$path')" >/dev/null 2>&1
    fi ;;
esac
exit 0
