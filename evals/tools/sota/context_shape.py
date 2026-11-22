"""context_shape.py TAG: size and make-up of the reader context (GPT-4o runs of the five sets), split by
right answers, wrong answers with every gold turn counted present, and wrong answers missing one.
Needs tiktoken (the experiments venv) and TIKTOKEN_CACHE_DIR."""
import json, glob, re, collections, statistics, os, sys
import tiktoken
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
ARTIFACTS = pathlib.Path(os.environ.get("QUIPU_ARTIFACTS") or ROOT / "artifacts")
enc = tiktoken.get_encoding("o200k_base"); tok = lambda s: len(enc.encode(s))
base = str(ARTIFACTS) + "/"
TAG = sys.argv[1]
ds = {d["question_id"]: d for d in json.load(open(base + "experiments/upstream/longmemeval_s_cleaned.json"))}
fact_re = re.compile(r"^(\[q_msg_\d+\] \d{4}-\d{2}-\d{2} \([A-Za-z]{3}\)[^:]*: )(.*)$")
raw_re = re.compile(r"^\[(q_(?:msg|chunk)_[0-9_]+)\] ")
def words(s): return set(re.findall(r"[a-z0-9']+", s.lower())) - {"the", "user", "a", "an", "to", "of", "and", "is", "in", "on", "at", "their", "they", "has", "have", "been", "that", "for", "it", "s"}
def shape(ctx):
    sec = None; t = collections.Counter(); facts = []; prefix = 0; heads = 0; raw_lines = 0
    for line in ctx.splitlines():
        m = re.match(r"^<(/?)([a-z_]+)>$", line)
        if m:
            sec = None if m.group(1) else m.group(2); continue
        n = tok(line) + 1
        t[sec or "other"] += n
        if sec == "threads":
            fm = fact_re.match(line)
            if fm: facts.append(fm.group(2)); prefix += tok(fm.group(1))
            elif line.startswith("## "): heads += n
        if sec == "sessions" and raw_re.match(line): raw_lines += 1
    # near-duplicate fact lines: Jaccard >= 0.6 with an earlier line
    dup = 0; seen = []
    for f in facts:
        w = words(f)
        if any(len(w & s) / max(len(w | s), 1) >= 0.6 for s in seen): dup += 1
        seen.append(w)
    return {"total": sum(t.values()), **{f"sec_{k}": v for k, v in t.items()}, "fact_lines": len(facts), "dup_facts": dup, "prefix_tokens": prefix, "topic_heading_tokens": heads, "raw_lines": raw_lines}
rows = []
for s in ["tr-tune", "dev", "tr-confirm", "tr-seen", "heldout"]:
    for c in glob.glob(base + f"sota/{TAG}-sota-{s}-4o/cases/*.json"):
        d = json.load(open(c))
        for r in d["rows"]:
            sh = shape(r["context"])
            gold = {tuple(g) for g in d["goldTurns"]}
            miss_any = {tuple(g) for g in (r["missingGoldTurns"] or [])}
            miss_raw = {tuple(g) for g in ((r.get("rawOnly") or {}).get("missingGoldTurns") or [])}
            rows.append({"q": d["questionId"], "type": ds[d["questionId"]]["question_type"], "budget": r["budget"], "correct": bool(r["correct"]), "gold": len(gold), "miss_any": len(miss_any), "fact_only": len(miss_raw - miss_any), **sh})
def mean(xs): return round(statistics.mean(xs), 1) if xs else None
for bud in (1024, 4096):
    print("budget", bud)
    groups = {"right": [r for r in rows if r["budget"] == bud and r["correct"]],
              "wrong, gold in context": [r for r in rows if r["budget"] == bud and not r["correct"] and r["miss_any"] == 0 and r["gold"]],
              "wrong, gold missing": [r for r in rows if r["budget"] == bud and not r["correct"] and r["miss_any"] > 0]}
    for name, g in groups.items():
        if not g: continue
        print(f"  {name:24s} n={len(g):3d} tokens {mean([r['total'] for r in g])}  threads {mean([r.get('sec_threads', 0) for r in g])}  sessions {mean([r.get('sec_sessions', 0) for r in g])}  other {mean([r['total'] - r.get('sec_threads', 0) - r.get('sec_sessions', 0) for r in g])}")
        print(f"  {'':24s} fact lines {mean([r['fact_lines'] for r in g])}  near-duplicate {mean([r['dup_facts'] for r in g])} ({round(100*sum(r['dup_facts'] for r in g)/max(sum(r['fact_lines'] for r in g),1))}%)  line-prefix tokens {mean([r['prefix_tokens'] for r in g])}  topic headings {mean([r['topic_heading_tokens'] for r in g])}  raw lines {mean([r['raw_lines'] for r in g])}")
        print(f"  {'':24s} gold turns {sum(r['gold'] for r in g)}, shown only as an extracted fact (no raw text) {sum(r['fact_only'] for r in g)}; questions with at least one such turn {sum(1 for r in g if r['fact_only'])}")
