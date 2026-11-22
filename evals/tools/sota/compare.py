"""compare.py BASE NEW [BASE NEW ...]: correct counts per budget and the questions that changed, summed over the pairs."""
import json, sys, collections
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
ARTIFACTS = pathlib.Path(os.environ.get("QUIPU_ARTIFACTS") or ROOT / "artifacts")
A = str(ARTIFACTS / "sota") + "/"
tot = collections.defaultdict(lambda: [0, 0, 0, 0, 0]); changed = []
skipped = collections.Counter()
def rows(name):
    r = json.load(open(A + name + "/report.json"))["rows"]
    return {(x["questionId"], str(b["budget"])): b for x in r for b in x["budgets"]} if "budgets" in r[0] else r
pairs = list(zip(sys.argv[1::2], sys.argv[2::2]))
for base, new in pairs:
    rb, rn = json.load(open(A + base + "/report.json"))["rows"], json.load(open(A + new + "/report.json"))["rows"]
    kb = {(x["questionId"], x["budget"]): x for x in rb}; kn = {(x["questionId"], x["budget"]): x for x in rn}
    for k in sorted(kb):
        if k not in kn: continue
        # A row that errored (a refused provider call) is not a wrong answer.
        if kb[k].get("status", "ok") != "ok" or kn[k].get("status", "ok") != "ok":
            skipped[k[1]] += 1; continue
        b, n = kb[k], kn[k]; t = tot[k[1]]; t[0] += 1; t[1] += bool(b["correct"]); t[2] += bool(n["correct"])
        if bool(b["correct"]) != bool(n["correct"]):
            t[3 if n["correct"] else 4] += 1; changed.append((k[1], "WIN " if n["correct"] else "LOSS", k[0], base.split("-")[2]))
for budget, t in sorted(tot.items()): print(f"budget {budget}: n={t[0]} base={t[1]} new={t[2]} wins={t[3]} losses={t[4]}")
for budget, n in sorted(skipped.items()): print(f"budget {budget}: {n} rows left out, errored in one of the runs")
for c in sorted(changed): print(*c)
