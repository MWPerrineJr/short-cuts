#!/usr/bin/env bash
# Copy the AI-native project template into a project folder.
#
#   ~/short-cuts/templates/ai-native-project/install.sh <project-dir>
#
# Never overwrites a file that already exists in the project, so it is safe to
# re-run on an existing repo to pick up pieces you don't have yet.
set -euo pipefail

src="$(cd "$(dirname "$0")" && pwd)"
dest="${1:?usage: install.sh <project-dir>}"
mkdir -p "$dest"
dest="$(cd "$dest" && pwd)"

copied=0; skipped=0
while IFS= read -r -d '' f; do
  rel="${f#"$src"/}"
  case "$rel" in README.md|install.sh) continue ;; esac
  # The template keeps Claude config in claude/ (visible, easy to browse);
  # projects need it in .claude/ where Claude Code looks for it.
  case "$rel" in claude/*) rel=".${rel}" ;; esac
  if [ -e "$dest/$rel" ]; then
    echo "skip   $rel (exists)"; skipped=$((skipped + 1))
  else
    mkdir -p "$(dirname "$dest/$rel")"
    cp -p "$f" "$dest/$rel"
    echo "add    $rel"; copied=$((copied + 1))
  fi
done < <(find "$src" -type f ! -name '.DS_Store' -print0)

chmod +x "$dest"/.claude/hooks/*.sh 2>/dev/null || true
mkdir -p "$dest"/data/raw "$dest"/data/processed "$dest"/reports/figures "$dest"/notebooks

# Keep data, secrets and generated monitoring output out of git.
gi="$dest/.gitignore"
touch "$gi"
for line in "data/raw/" "data/processed/" ".env" ".env.*" "!.env.example" \
            "monitoring/last_breach.json" ".claude/LOCK_TESTS" ".claude/settings.local.json"; do
  grep -qxF "$line" "$gi" || echo "$line" >> "$gi"
done

echo
echo "Done: $copied added, $skipped skipped. Next:"
echo "  1. Fill the placeholders in CLAUDE.md and CHECKLIST.md"
echo "  2. Start Stage 1: describe the problem to Claude and write docs/intent.md"
