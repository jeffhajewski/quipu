"""Totals of a run tag against a base tag over the five sets, per reader and budget."""
import json, sys
import os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
ARTIFACTS = pathlib.Path(os.environ.get("QUIPU_ARTIFACTS") or ROOT / "artifacts")
A = str(ARTIFACTS / "sota") + "/"
base, new = sys.argv[1], sys.argv[2]
sets = ["tr-tune", "dev", "tr-confirm", "tr-seen", "heldout"]
for reader in ["mini", "4o"]:
    tot = {1024: [0, 0, 0, 0, 0], 4096: [0, 0, 0, 0, 0]}
    temporal = {1024: [0, 0, 0], 4096: [0, 0, 0]}
    for s in sets:
        try:
            rb = {(r["questionId"], r["budget"]): r for r in json.load(open(f"{A}{base}-sota-{s}-{reader}/report.json"))["rows"]}
            rn = {(r["questionId"], r["budget"]): r for r in json.load(open(f"{A}{new}-sota-{s}-{reader}/report.json"))["rows"]}
        except FileNotFoundError:
            print(reader, s, "missing"); continue
        line = []
        for b in (1024, 4096):
            # Rows that errored in either run (a refused provider call) are left out, not counted wrong.
            keys = [k for k in rb if k[1] == b and k in rn and rb[k].get("status", "ok") == "ok" and rn[k].get("status", "ok") == "ok"]
            cb = sum(bool(rb[k]["correct"]) for k in keys); cn = sum(bool(rn[k]["correct"]) for k in keys)
            w = [k[0] for k in keys if rn[k]["correct"] and not rb[k]["correct"]]; l = [k[0] for k in keys if rb[k]["correct"] and not rn[k]["correct"]]
            t = tot[b]; t[0] += len(keys); t[1] += cb; t[2] += cn; t[3] += len(w); t[4] += len(l)
            if s.startswith("tr-"):
                temporal[b][0] += len(keys); temporal[b][1] += cb; temporal[b][2] += cn
            line.append(f"{b}: {cb}->{cn} (+{len(w)} -{len(l)}) W{w} L{l}")
        print(reader, s, len(keys), " | ".join(line))
    for b in (1024, 4096):
        t = tot[b]; tp = temporal[b]
        print(f"  {reader} ALL {b}: n={t[0]} {t[1]}->{t[2]} wins={t[3]} losses={t[4]} | temporal n={tp[0]} {tp[1]}->{tp[2]} | other n={t[0]-tp[0]} {t[1]-tp[1]}->{t[2]-tp[2]}")
