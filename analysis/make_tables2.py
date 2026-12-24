"""Tableaux 'types de questions' et 'décomposition' (tables2.tex) depuis le fichier fusionné.
Usage : python make_tables2.py merged.jsonl out_tables2.tex"""
import json, re, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
SL = ["qwen2.5-1.5b", "qwen2.5-3b", "phi3.5-mini"]; L = ["en", "tn_ar", "tunizi", "cs"]
nq = len({r["n"] for r in rows if r["model"] in SL}); nq7 = len({r["n"] for r in rows if r["model"] == "qwen2.5-7b"})
def acc(f):
    v = [r["label"] == "correct" for r in rows if f(r)]
    return round(100 * sum(v) / len(v)) if v else "--"
TY = [("comparison", "Comparison"), ("inference", "Inference"), ("compositional", "Compositional"), ("bridge_comparison", "Bridge-comp.")]
out = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llcccc}", r"\toprule",
       r"Type & Cond. & EN & TN-Arab & Tunizi & TN-FR \\", r"\midrule"]
for t, tn in TY:
    for c, cn in [("direct", "Direct"), ("decomp", "Decomp.")]:
        vals = [acc(lambda r, t=t, c=c, l=l: r["model"] in SL and r["type"] == t and r["condition"] == c and r["lang"] == l) for l in L]
        out.append(f"{tn if c == 'direct' else ''} & {cn} & " + " & ".join(map(str, vals)) + r" \\")
out += [r"\bottomrule", r"\end{tabular}",
        r"\caption{Accuracy (\%) of the three SLMs (pooled, " + str(nq) + r" questions) by question type, Direct vs.\ Decomp.}",
        r"\label{tab:types}", r"\end{table}", ""]
UNK = re.compile(r"(i don'?t know|unknown|not (?:mentioned|provided|available|given|specified|found)|no information|cannot (?:be )?determine|not enough|n/?a\b)", re.I)
AR = re.compile(r"[\u0600-\u06FF]"); EN = set("who what when where which is was the of born did director film directed".split())
def isen(s):
    if AR.search(s): return False
    return sum(w in EN for w in re.findall(r"[a-z']+", s.lower())) >= 2
def stats(models):
    res = {}
    for l in L:
        sub = [r for r in rows if r["model"] in models and r["condition"] == "decomp" and r["lang"] == l]
        en = fu = h = 0; comp = cc = 0
        for r in sub:
            f = re.findall(r"Follow up:\s*(.*)", r.get("trace") or ""); ia = re.findall(r"Intermediate answer:\s*(.*)", r.get("trace") or "")
            if f:
                h += 1; en += isen(f[0]); fu += bool(ia and UNK.search(ia[0]))
            if ia and not any(UNK.search(a) for a in ia):
                comp += 1; cc += r["label"] == "correct"
        res[l] = (round(100 * en / max(h, 1)), round(100 * fu / max(h, 1)), round(100 * cc / max(comp, 1)) if comp else "--")
    return res
out += [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{lcccc}", r"\toprule",
        r" & EN & TN-Arab & Tunizi & TN-FR \\", r"\midrule"]
for models, name in [(SL, "Three SLMs"), (["qwen2.5-7b"], "Qwen2.5-7B")]:
    s = stats(models)
    out.append(r"\multicolumn{5}{l}{\textit{" + name + r"}} \\")
    for i, lab in enumerate(["Sub-questions in English", "First sub-answer unknown", "Correct when no sub-answer unknown"]):
        out.append(lab + " & " + " & ".join(str(s[l][i]) for l in L) + r" \\")
    if name == "Three SLMs": out.append(r"\midrule")
out += [r"\bottomrule", r"\end{tabular}",
        r"\caption{What happens inside decomposition (\%). ``Sub-answer unknown'': the model answers its own sub-question with ``I don't know'' or similar. Last row: accuracy of the final answer when every sub-question received an answer.}",
        r"\label{tab:decomp}", r"\end{table}"]
open(sys.argv[2], "w").write("\n".join(out) + "\n")
print("ok", nq, nq7)
