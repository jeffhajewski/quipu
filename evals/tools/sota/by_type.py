"""by_type.py TAG [TAG ...]: accuracy per official question type (abstention folded into its type), with
95% Wilson intervals, pooled over the five sets of each run tag and each reader that has runs."""
import json, glob, collections, math, sys
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
ARTIFACTS = pathlib.Path(os.environ.get("QUIPU_ARTIFACTS") or ROOT / "artifacts")
base = str(ARTIFACTS) + "/"
ds = json.load(open(base + "experiments/upstream/longmemeval_s_cleaned.json"))
qtype = {d["question_id"]: d["question_type"] for d in ds}
full = collections.Counter(qtype.values())
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; den = 1 + z*z/n; c = (p + z*z/(2*n)) / den; h = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return (100*(c-h), 100*(c+h))
def load(patterns):
    rows = {}
    for pat in patterns:
        for c in glob.glob(base + "sota/" + pat + "/cases/*.json"):
            d = json.load(open(c)); q = d["questionId"]
            rows[q] = {r["budget"]: (r.get("correct"), r.get("contextTokens"), r.get("missingGoldTurns")) for r in d["rows"] if r.get("status", "ok") == "ok"}
    return rows
def table(name, rows):
    print(f"== {name}: {len(rows)} unique questions")
    for bud in (1024, 4096):
        tot_k = tot_n = 0; est = 0.0
        print(f"  budget {bud}")
        for t in ["temporal-reasoning", "knowledge-update", "multi-session", "single-session-user", "single-session-assistant", "single-session-preference"]:
            qs = [q for q in rows if qtype.get(q) == t and bud in rows[q]]
            n = len(qs); k = sum(bool(rows[q][bud][0]) for q in qs)
            lo, hi = wilson(k, n)
            print(f"    {t:26s} {k:3d}/{n:3d} of {full[t]:3d}  {100*k/max(n,1):5.1f}%  [{lo:.0f}, {hi:.0f}]")
            tot_k += k; tot_n += n; est += (k / n if n else 0) * full[t]
        ab = [q for q in rows if q.endswith("_abs") and bud in rows[q]]
        print(f"    (abstention, already counted above) {sum(bool(rows[q][bud][0]) for q in ab)}/{len(ab)} of 30")
        print(f"    pooled {tot_k}/{tot_n}; type-weighted estimate of the 500: {est/5:.1f}%")
five = lambda tag, r: [f"{tag}-sota-{s}-{r}" for s in ["tr-tune", "dev", "tr-confirm", "tr-seen", "heldout"]]
for tag in sys.argv[1:]:
    for reader in ("4o", "mini"):
        rows = load(five(tag, reader))
        if rows: table(f"{tag}, reader {reader}", rows)
