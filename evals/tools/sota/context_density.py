"""context_density.py TAG: what share of the reader context is gold evidence, other user text, assistant
text and fact lines, and how far in the first gold evidence appears (GPT-4o runs of the five sets).
Needs tiktoken (the experiments venv) and TIKTOKEN_CACHE_DIR."""
import json, glob, re, collections, statistics, sys
import tiktoken
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
ARTIFACTS = pathlib.Path(os.environ.get("QUIPU_ARTIFACTS") or ROOT / "artifacts")
enc = tiktoken.get_encoding("o200k_base"); tok = lambda s: len(enc.encode(s))
base = str(ARTIFACTS) + "/"
TAG = sys.argv[1]
ds = {d["question_id"]: d for d in json.load(open(base + "experiments/upstream/longmemeval_s_cleaned.json"))}
raw_re = re.compile(r"^\[(q_(?:msg|chunk)_[0-9_]+)\] (user|assistant)")
fact_re = re.compile(r"^\[(q_msg_\d+)\] \d{4}-\d{2}-\d{2} ")
out = collections.defaultdict(list)
for s in ["tr-tune", "dev", "tr-confirm", "tr-seen", "heldout"]:
    for c in glob.glob(base + f"sota/{TAG}-sota-{s}-4o/cases/*.json"):
        d = json.load(open(c)); gold = {tuple(g) for g in d["goldTurns"]}
        if not gold: continue
        for r in d["rows"]:
            turn_of = {}
            for it in r["itemRefs"]:
                for t in it["turns"]: turn_of.setdefault(it["qid"], set()).add(tuple(t))
            sec = None; raw_tok = raw_gold = asst = 0; fact_tok = fact_gold = fact_known = 0; total = 0; first_gold = None; pos = 0
            for line in r["context"].splitlines():
                m = re.match(r"^<(/?)([a-z_]+)>$", line)
                if m: sec = None if m.group(1) else m.group(2); continue
                n = tok(line) + 1; total += n
                if sec == "sessions":
                    rm = raw_re.match(line)
                    if rm:
                        raw_tok += n
                        qid = rm.group(1); mq = re.sub(r"^q_chunk_(\d+)_\d+$", r"q_msg_\1", qid)
                        is_gold = bool((turn_of.get(qid, set()) | turn_of.get(mq, set())) & gold)
                        if is_gold: raw_gold += n
                        if rm.group(2) == "assistant" and not is_gold: asst += n
                        if is_gold and first_gold is None: first_gold = pos
                elif sec == "threads":
                    fm = fact_re.match(line)
                    if fm:
                        fact_tok += n
                        if fm.group(1) in turn_of:
                            fact_known += n
                            if turn_of[fm.group(1)] & gold:
                                fact_gold += n
                                if first_gold is None: first_gold = pos
                pos += n
            key = (r["budget"], "right" if r["correct"] else ("wrong, gold in context" if not r["missingGoldTurns"] else "wrong, gold missing"))
            out[key].append((total, raw_tok, raw_gold, asst, fact_tok, fact_gold, (first_gold / total) if first_gold is not None else None))
for key in sorted(out):
    g = out[key]; T = sum(x[0] for x in g)
    fg = [x[6] for x in g if x[6] is not None]
    print(f"{key[0]} {key[1]:24s} n={len(g):3d}: raw gold-turn text {100*sum(x[2] for x in g)/T:4.1f}% of context; other raw user text {100*sum(x[1]-x[2]-x[3] for x in g)/T:4.1f}%; assistant text not gold {100*sum(x[3] for x in g)/T:4.1f}%; fact lines {100*sum(x[4] for x in g)/T:4.1f}% (from gold turns {100*sum(x[5] for x in g)/T:4.1f}%); first gold evidence at {round(100*statistics.median(fg)) if fg else None}% of the way in")
