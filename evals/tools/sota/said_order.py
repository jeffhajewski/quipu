"""said_order.py RUN [RUN ...]: among adjacent fact lines of one block with the same said-date and no
event note, how often does the later line come from an earlier message? Lines placed on another day by
an event date the pattern does not see are counted too, so the figure is an upper bound."""
import json, glob, re, sys
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
ARTIFACTS = pathlib.Path(os.environ.get("QUIPU_ARTIFACTS") or ROOT / "artifacts")
line_re = re.compile(r"^\[q_msg_(\d+)\] (\d{4}-\d{2}-\d{2}) \([A-Za-z]{3}\)[^:]*: (.*)$")
for run in sys.argv[1:]:
    for bud in (1024, 4096):
        pairs = bad = cases_bad = cases = 0
        for f in glob.glob(f"{ARTIFACTS}/sota/{run}/cases/*.json"):
            d = json.load(open(f)); r = next(r for r in d["rows"] if r["budget"] == bud)
            prev = None; case_bad = False
            for line in r["context"].splitlines():
                m = line_re.match(line)
                if not m or "(about " in line or line.startswith("##"):
                    prev = None if not m else prev
                    if not m: continue
                    prev = None; continue
                cur = (int(m.group(1)), m.group(2))
                if prev and prev[1] == cur[1]:
                    pairs += 1
                    if cur[0] < prev[0]: bad += 1; case_bad = True
                prev = cur
            cases += 1; cases_bad += case_bad
        print(f"{run} {bud}: same-day adjacent pairs {pairs}, later line from an earlier message {bad} ({100*bad/max(pairs,1):.0f}%), contexts affected {cases_bad}/{cases}")
