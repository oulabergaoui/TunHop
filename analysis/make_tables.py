"""Generate LaTeX tables and number macros for the CHOMPS paper from resultats.jsonl.

Usage: python make_tables.py resultats.jsonl
Writes tables.tex and numbers.tex next to this script. Missing runs are shown as "--".
Definitions follow tunhop_exp.summarize(): accuracy and hallucination rate over all 100 answers;
AUROC computed on answered items only (abstentions removed), hallucination = positive class.
"""
import collections
import json
import os
import sys

H = {"halluc_invented", "halluc_misgrounded", "wrong_yesno"}
MODELS = [("qwen2.5-1.5b", "Qwen2.5-1.5B"), ("qwen2.5-3b", "Qwen2.5-3B"),
          ("phi3.5-mini", "Phi-3.5-mini (3.8B)"), ("qwen2.5-7b", "Qwen2.5-7B (4-bit)")]
CONDS = [("closed", "Closed-book"), ("direct", "Direct"), ("cot", "CoT"), ("decomp", "Decomp.")]
LANGS = [("en", "EN"), ("tn_ar", "TN-Arab"), ("tunizi", "Tunizi"), ("cs", "TN-FR")]
SLMS = ["qwen2.5-1.5b", "qwen2.5-3b", "phi3.5-mini"]


def auroc(scores, targets):
    pos = [s for s, t in zip(scores, targets) if t]
    neg = [s for s, t in zip(scores, targets) if not t]
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def main(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["model"], r["condition"], r["lang"])].append(r)
    here = os.path.dirname(os.path.abspath(__file__))

    # ---- Table 1: accuracy / hallucination rate
    t = ["\\begin{table*}[t]", "\\centering", "\\small", "\\begin{tabular}{llcccc}", "\\toprule",
         "Model & Condition & " + " & ".join(l for _, l in LANGS) + " \\\\", "\\midrule"]
    for mi, (m, mname) in enumerate(MODELS):
        for ci, (c, cname) in enumerate(CONDS):
            cells = []
            for l, _ in LANGS:
                rs = g.get((m, c, l))
                if not rs:
                    cells.append("--")
                    continue
                n = len(rs)
                acc = sum(r["label"] == "correct" for r in rs) / n
                hal = sum(r["label"] in H for r in rs) / n
                cells.append(f"{acc*100:.0f} / {hal*100:.0f}")
            t.append((mname if ci == 0 else "") + f" & {cname} & " + " & ".join(cells) + " \\\\")
        if mi < len(MODELS) - 1:
            t.append("\\midrule")
    t += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Accuracy / hallucination rate (\\%) on the 100 pilot questions, per model, condition and "
          "question version. Hallucination = confident wrong answer (abstentions excluded).}",
          "\\label{tab:main}", "\\end{table*}"]

    # ---- Table 2: detector AUROC per language (SLMs, context conditions)
    t2 = ["\\begin{table}[t]", "\\centering", "\\small", "\\begin{tabular}{lcccc}", "\\toprule",
          "Detector & " + " & ".join(l for _, l in LANGS) + " \\\\", "\\midrule"]
    for gi, (gname, gmodels) in enumerate([("Three SLMs", SLMS), ("Qwen2.5-7B", ["qwen2.5-7b"])]):
        if gi: t2.append("\\midrule")
        t2.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{gname}}}}} \\\\")
        for key, name in [("score_sc", "Self-consistency"), ("score_verify", "Self-verification"),
                          ("score_support", "Lexical support")]:
            cells = []
            for l, _ in LANGS:
                rs = [r for r in rows if r["model"] in gmodels and r["lang"] == l and r["condition"] != "closed"
                      and r["label"] != "abstention" and r.get(key) is not None
                      and not (key == "score_sc" and r["condition"] == "decomp")]
                a = auroc([r[key] for r in rs], [r["label"] in H for r in rs])
                cells.append("--" if a is None else f"{a:.2f}")
            t2.append(f"{name} & " + " & ".join(cells) + " \\\\")
    used = sorted({r["model"] for r in rows if r["model"] in SLMS})
    t2 += ["\\bottomrule", "\\end{tabular}",
           "\\caption{AUROC of the three detectors (0.5 = chance), answered items of the context conditions, "
           "pooled over the three SLMs, and for Qwen2.5-7B. Self-consistency is not defined for "
           "decomposition.}", "\\label{tab:det}", "\\end{table}"]

    open(os.path.join(here, "tables.tex"), "w", encoding="utf-8").write("\n".join(t + [""] + t2) + "\n")

    # ---- numbers used in the text
    def acc_of(models, cond, lang):
        rs = [r for m in models for r in g.get((m, cond, lang), [])]
        return (100 * sum(r["label"] == "correct" for r in rs) / len(rs)) if rs else float("nan")
    done = [m for m in SLMS if all(g.get((m, c, l)) for c, _ in CONDS for l, _ in LANGS)]
    macros = {"nDoneSLM": str(len(done)), "nRows": str(len(rows)),
              "nCells": str(len(g)), "nCellsTotal": str(len(MODELS) * len(CONDS) * len(LANGS))}
    for l, tag in [("en", "En"), ("tn_ar", "Ar"), ("tunizi", "Tz"), ("cs", "Cs")]:
        macros["accDirect" + tag] = f"{acc_of(done, 'direct', l):.0f}"
        macros["accDecomp" + tag] = f"{acc_of(done, 'decomp', l):.0f}"
    ctx = [r for r in rows if r["model"] in SLMS and r["condition"] != "closed" and r["label"] in H]
    if ctx:
        macros["misgShare"] = f"{100 * sum(r['label'] == 'halluc_misgrounded' for r in ctx) / len(ctx):.0f}"
        macros["inventShare"] = f"{100 * sum(r['label'] == 'halluc_invented' for r in ctx) / len(ctx):.0f}"
    rs = g.get(("qwen2.5-3b", "direct", "en"), [])
    if rs:
        macros["abstThreeDirectEn"] = f"{100 * sum(r['label'] == 'abstention' for r in rs) / len(rs):.0f}"
    open(os.path.join(here, "numbers.tex"), "w", encoding="utf-8").write(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    print("done SLMs:", done, macros)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "resultats.jsonl")
