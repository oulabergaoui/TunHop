"""Tous les chiffres cités dans le texte de l'article, recalculés depuis un ou plusieurs fichiers de résultats.
Usage : python stats150.py resultats.jsonl [resultats_extension.jsonl]"""
import json, sys, random, collections
H = {"halluc_invented", "halluc_misgrounded", "wrong_yesno"}
SLMS = ["qwen2.5-1.5b", "qwen2.5-3b", "phi3.5-mini"]
TN = ["tn_ar", "tunizi", "cs"]
rows = [json.loads(l) for p in sys.argv[1:] for l in open(p, encoding="utf-8") if l.strip()]
R = {(r["model"], r["condition"], r["lang"], r["n"]): r for r in rows}
qs = sorted({r["n"] for r in rows if r["model"] != "qwen2.5-7b"})
qs7 = sorted({r["n"] for r in rows if r["model"] == "qwen2.5-7b"})
print("questions SLM :", len(qs), " questions 7B :", len(qs7), " lignes :", len(rows), " cases complètes :",
      sum(1 for k, v in collections.Counter((r['model'], r['condition'], r['lang']) for r in rows).items() if v == len(qs)))
ok = lambda m, c, l, n: 1.0 if R[(m, c, l, n)]["label"] == "correct" else 0.0
ab = lambda m, c, l, n: 1.0 if R[(m, c, l, n)]["label"] == "abstention" else 0.0
def acc(ms, c, l, Q=None):
    Q = Q if Q is not None else (qs7 if ms == ["qwen2.5-7b"] else qs)
    return 100 * sum(ok(m, c, l, n) for m in ms for n in Q) / (len(ms) * len(Q))
def boot(f, B=2000, seed=0, base=None):
    base = base or qs; rng = random.Random(seed); v = []
    for _ in range(B):
        Q = [rng.choice(base) for _ in base]; v.append(f(Q))
    v.sort(); return round(v[int(.025 * B)]), round(v[int(.975 * B) - 1])
print("\n== Q1 SLM Direct :", {l: round(acc(SLMS, "direct", l)) for l in ["en"] + TN})
for l in TN: print("  baisse EN->", l, round(acc(SLMS, "direct", "en") - acc(SLMS, "direct", l)), "IC95", boot(lambda Q, l=l: acc(SLMS, "direct", "en", Q) - acc(SLMS, "direct", l, Q)))
print("== 7B Direct :", {l: round(acc(["qwen2.5-7b"], "direct", l)) for l in ["en"] + TN})
for l in TN: print("  baisse EN->", l, round(acc(["qwen2.5-7b"], "direct", "en") - acc(["qwen2.5-7b"], "direct", l)), "IC95", boot(lambda Q, l=l: acc(["qwen2.5-7b"], "direct", "en", Q) - acc(["qwen2.5-7b"], "direct", l, Q), base=qs7))
print("== closed-book EN par SLM :", {m: round(acc([m], "closed", "en")) for m in SLMS}, " 3B closed :", {l: round(acc(["qwen2.5-3b"], "closed", l)) for l in ["en"] + TN})
print("== abstention Qwen3B direct EN :", round(100 * sum(ab("qwen2.5-3b", "direct", "en", n) for n in qs) / len(qs)))
ctx = [r for r in rows if r["condition"] != "closed" and r["model"] in SLMS and r["label"] in H]
print("== part misgrounded / invented (SLM, contexte) :", round(100 * sum(r['label'] == 'halluc_misgrounded' for r in ctx) / len(ctx)), round(100 * sum(r['label'] == 'halluc_invented' for r in ctx) / len(ctx)))
ctx7 = [r for r in rows if r["condition"] != "closed" and r["label"] in H]
print("   (tous modèles) :", round(100 * sum(r['label'] == 'halluc_misgrounded' for r in ctx7) / len(ctx7)))
print("\n== Q2 SLM direct->decomp EN par modèle :", {m: (round(acc([m], "direct", "en")), round(acc([m], "decomp", "en")), round(acc([m], "cot", "en"))) for m in SLMS})
for l in TN: print("  SLM", l, round(acc(SLMS, "direct", l)), "->", round(acc(SLMS, "decomp", l)), "IC95 diff", boot(lambda Q, l=l: acc(SLMS, "decomp", l, Q) - acc(SLMS, "direct", l, Q)))
abst = lambda c: round(100 * sum(ab(m, c, l, n) for m in SLMS for l in TN for n in qs) / (len(SLMS) * len(TN) * len(qs)))
print("  abstention SLM (TN) direct -> decomp :", abst("direct"), "->", abst("decomp"))
abst_all = lambda c: round(100 * sum(ab(m, c, l, n) for m in SLMS for l in ["en"] + TN for n in qs) / (len(SLMS) * 4 * len(qs)))
print("  abstention SLM (4 langues) direct -> decomp :", abst_all("direct"), "->", abst_all("decomp"))
for l in ["en"] + TN: print("  7B", l, round(acc(["qwen2.5-7b"], "direct", l)), "->", round(acc(["qwen2.5-7b"], "decomp", l)), "IC95 diff", boot(lambda Q, l=l: acc(["qwen2.5-7b"], "decomp", l, Q) - acc(["qwen2.5-7b"], "direct", l, Q), base=qs7))
print("  7B Tunizi decomp abstention :", round(100 * sum(ab("qwen2.5-7b", "decomp", "tunizi", n) for n in qs7) / len(qs7)))
