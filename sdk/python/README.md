# quipu-memory

Thin Python SDK and live coding-agent session tap for the Quipu daemon.

## Basic Usage

```python
from quipu import Quipu

with Quipu.local(
    db_path="/tmp/quipu.lattice",
    embedding_provider="local",
    reranker_url="local",
) as q:
    print(q.health()["status"])
    q.remember(
        session_id="sess-1",
        scope={"projectId": "repo:quipu"},
        messages=[{"role": "user", "content": "Use pnpm and run just test before committing."}],
    )
    ctx = q.retrieve(
        query="What should I know before editing this repo?",
        session_id="sess-1",
        scope={"projectId": "repo:quipu"},
        thinking_mode="auto",
        options={"facts": True, "queryExpansion": "rules", "logRetrieval": True},
    )
    print(ctx["prompt"])
```

## Live Agent Session Tap (`python3 -m quipu.tap`)

Incrementally ingest or tail real coding-agent JSONL transcripts (Claude Code,
OpenCode, Codex, or OpenAI-style JSONL) into Quipu while watching the live graph
in `--read-only` Quipu Studio with zero lock contention:

```bash
# One-shot incremental ingest (persists byte offsets in <db>.tap-cursor.json):
python3 -m quipu.tap ~/.claude/projects/ --db ~/.quipu/default/quipu.lattice --once

# Continuous live tail with automatic sleep-time consolidation:
python3 -m quipu.tap ~/.claude/projects/ \
  --db ~/.quipu/default/quipu.lattice \
  --embedding-provider local \
  --reranker-url local \
  --watch \
  --sleep-every 20 \
  --sleep-on-idle

# Open Quipu Studio concurrently in a second terminal (zero lock contention):
quipu --db ~/.quipu/default/quipu.lattice dashboard --read-only --port 7338
```
