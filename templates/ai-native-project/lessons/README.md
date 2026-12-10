# Lessons

One file per incident or surprising result: `YYYY-MM-DD-short-name.md`.
Claude reads this folder when investigating new problems, so write for a
future reader who has no context.

## Template

```markdown
# <What happened, in one line>

Date: <YYYY-MM-DD> · Detected by: <bands.yaml tier | review | user report>

## What we saw
<Metric, values, time window, links to runs or dashboards.>

## Root cause
<The actual cause, with evidence.>

## Fix
<PR / commit, and what changed.>

## Guard added
<Test, eval case, hook or CLAUDE.md line that stops it recurring.>

## What to look at first next time
<The shortcut you wish you had.>
```
