"""Résultats de l'expérience de correction (self-translate, glossaire) + tableau LaTeX.
Usage : python make_fix.py merged.jsonl resultats_fix.jsonl out_tabfix.tex"""
import json, sys, random, collections
base = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
fix = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
SL = ["qwen2.5-1.5b", "qwen2.5-3b", "phi3.5-mini"]; TN = ["tn_ar", "tunizi", "cs"]
R = {}
for r in base + fix:
    if r["model"] in SL: R[(r["model"], r["condition"], r["lang"], int(r["n"]))] = r["label"]
qs = sorted({k[3] for k in R if k[1] == "st_direct"} or {k[3] for k in R})
CONDS = [("direct", "Direct"), ("st_direct", "+ self-translate"), ("gl_direct", "+ glossary"),
         ("decomp", "Decomp."), ("st_decomp", "+ self-translate"), ("gl_decomp", "+ glossary")]
def acc(c, l, Q, ms=SL, lab="correct"):
    v = [R.get((m, c, l, n)) == lab for m in ms for n in Q if (m, c, l, n) in R]
    return 100 * sum(v) / len(v) if v else float("nan")
def boot(c1, c2, l, B=2000):
    rng = random.Random(0); d = []
    for _ in range(B):
        Q = [rng.choice(qs) for _ in qs]; d.append(acc(c2, l, Q) - acc(c1, l, Q))
    d.sort(); return round(d[int(.025 * B)]), round(d[int(.975 * B) - 1])
print("questions :", len(qs))
for c, cn in CONDS:
    print(f"{c:10s}", {l: round(acc(c, l, qs)) for l in TN}, " abst:", {l: round(acc(c, l, qs, lab='abstention')) for l in TN})
for c1, c2 in [("direct", "st_direct"), ("direct", "gl_direct"), ("decomp", "st_decomp"), ("decomp", "gl_decomp")]:
    print(c1, "->", c2, {l: (round(acc(c2, l, qs) - acc(c1, l, qs)), boot(c1, c2, l)) for l in TN})
EN = {(m, int(n)): None for m in SL for n in qs}
print("référence EN direct / decomp :", round(acc("direct", "en", qs)), round(acc("decomp", "en", qs)))
out = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lccc}", r"\toprule",
       r" & TN-Arab & Tunizi & TN-FR \\", r"\midrule"]
for i, (c, cn) in enumerate(CONDS):
    if i == 3: out.append(r"\midrule")
    out.append(cn + " & " + " & ".join(f"{acc(c, l, qs):.0f}" for l in TN) + r" \\")
out += [r"\bottomrule", r"\end{tabular}",
        r"\caption{Accuracy (\%) of the three SLMs (pooled, " + str(len(qs)) + r" questions) with the two corrections: the model first rewrites the Tunisian question in English itself (self-translate), or receives a glossary of " + "37" + r" general Tunisian words validated by two native speakers. English reference: " + f"{acc('direct','en',qs):.0f}" + r" (Direct) and " + f"{acc('decomp','en',qs):.0f}" + r" (Decomp.).}",
        r"\label{tab:fix}", r"\end{table}"]
open(sys.argv[3], "w").write("\n".join(out) + "\n"); print("ok")
