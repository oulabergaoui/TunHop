"""Fusionne le pilote (1-100, corrigé) et l'extension (101-150) en un seul fichier homogène."""
import json, sys
out = sys.argv[-1]; seen = set(); rows = []
for p in sys.argv[1:-1]:
    for l in open(p, encoding="utf-8"):
        if not l.strip(): continue
        r = json.loads(l); r["n"] = int(r["n"])
        for k in ("f1", "score_sc", "score_verify", "score_support"):
            if r.get(k) not in (None, "", "None"):
                try: r[k] = float(r[k])
                except ValueError: pass
        key = (r["model"], r["condition"], r["lang"], r["n"])
        if key in seen: continue
        seen.add(key); rows.append(r)
with open(out, "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "lignes ->", out)
