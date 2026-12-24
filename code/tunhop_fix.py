"""TunHop — conditions de correction (« self-translate »).

Diagnostic de l'article : en tunisien, le modèle trouve souvent les faits mais perd le sens
de la question (mots comme « 9bal », « ba3ed », « jinsiya »). Correction testée :
le MÊME modèle réécrit d'abord la question tunisienne en une question anglaise claire
(aucun traducteur externe, aucune version anglaise de référence), puis
  - st_direct : réponse directe avec les paragraphes, sur la question réécrite ;
  - st_decomp : décomposition sur la question réécrite ; la réponse finale voit
                la question d'origine ET la question réécrite.
La réécriture est gardée dans la trace pour analyser sa qualité.
Seulement pour les versions tunisiennes (tn_ar, tunizi, cs).
"""
import json
import tunhop_exp_v2 as T

FIX_CONDITIONS = ["st_direct", "st_decomp"]
FIX_LANGS = ["tn_ar", "tunizi", "cs"]


def p_restate(q, lang):
    return (f"{T.LANG_NOTE[lang]}Rewrite this question as one clear question in English. "
            "Keep every name, title and date exactly as written. "
            "Keep the exact meaning, including words such as before/after, first/later, older/younger, "
            "father/mother, nationality or country. Write only the English question.\n\n"
            f"Question: {q}\nEnglish question:")


def p_final_st(q, q_en, lang, history):
    return (f"Facts found so far:\n{history}\n{T.LANG_NOTE[lang]}"
            f"Original question: {q}\nThe same question in English: {q_en}\n\n"
            "Using these facts, answer the question. " + T.ANSWER_RULE + "\nAnswer:")


def run_fix_condition(be, items, lang, cond, cfg):
    qs = [it["q"][lang] for it in items]
    ctxs = [T.context_text(it) for it in items]
    rest = be.generate([p_restate(q, lang) for q in qs], max_new_tokens=64, batch_size=cfg.batch_size)
    q_en = [T.first_line(r[0]) for r in rest]
    res = [{"q_restated": e, "trace": ""} for e in q_en]

    if cond == "st_direct":
        gens = be.generate([T.p_direct(e, "en", c) for e, c in zip(q_en, ctxs)],
                           max_new_tokens=24, batch_size=cfg.batch_size)
        for r, g in zip(res, gens):
            r["pred"] = T.first_line(g[0])

    elif cond == "st_decomp":
        hist = [""] * len(items)
        done = [None] * len(items)
        subqs = [[] for _ in items]
        for hop in range(cfg.max_hops + 1):
            active = [i for i in range(len(items)) if done[i] is None]
            if not active:
                break
            prompts = [T.p_decomp(q_en[i], "en", hist[i]) for i in active]
            pre = "Follow up:" if hop < cfg.min_hops else ""
            gens = be.generate(prompts, max_new_tokens=48, batch_size=cfg.batch_size,
                               stop="Intermediate answer", prefix=pre)
            need = []
            for i, g in zip(active, gens):
                text = pre + g[0]
                fin = T.extract_final(text)
                fu = T.extract_followup(text)
                if fin is not None and (fu is None or text.lower().find("so the final") < text.lower().find("follow up")):
                    done[i] = fin
                elif fu and hop < cfg.max_hops and fu not in subqs[i]:
                    subqs[i].append(fu)
                    need.append(i)
                else:
                    done[i] = ""
            if need:
                ans = be.generate([T.p_subanswer(subqs[i][-1], ctxs[i]) for i in need],
                                  max_new_tokens=24, batch_size=cfg.batch_size)
                for i, a in zip(need, ans):
                    hist[i] += f"Follow up: {subqs[i][-1]}\nIntermediate answer: {T.first_line(a[0])}\n"
        finals = be.generate([p_final_st(qs[i], q_en[i], lang, hist[i]) for i in range(len(items))],
                             max_new_tokens=24, batch_size=cfg.batch_size)
        for i, r in enumerate(res):
            r["pred"], r["trace"], r["n_subq"] = T.first_line(finals[i][0]), hist[i], len(subqs[i])
            r["selfask_final"] = done[i] or ""

    # même vérification par le modèle et même support lexical que les autres conditions
    vprompts = [T.p_verify(q, lang, c, r["pred"], False) for q, c, r in zip(qs, ctxs, res)]
    for r, pn in zip(res, be.no_prob(vprompts, batch_size=cfg.batch_size)):
        r["score_verify"] = pn
    for r, it in zip(res, items):
        r["score_support"] = 0.0 if T.in_context(r["pred"], it) else 1.0
    return res


def run_fix(be, model_name, items, out_jsonl, cfg, langs=FIX_LANGS, conditions=FIX_CONDITIONS):
    already = T.done_keys(out_jsonl)
    for lang in langs:
        sub = [it for it in items if lang in it["q"]]
        for cond in conditions:
            if (model_name, lang, cond) in already:
                print(f"[{model_name}] {lang}/{cond}: déjà fait")
                continue
            res = run_fix_condition(be, sub, lang, cond, cfg)
            with open(out_jsonl, "a", encoding="utf-8") as f:
                for it, r in zip(sub, res):
                    lab = T.label(r["pred"], it, "direct")
                    row = {"model": model_name, "lang": lang, "condition": cond, "n": it["n"],
                           "id": it["id"], "type": it["type"], "question": it["q"][lang],
                           "gold": it["answer"], "label": lab, "f1": T.f1(r["pred"], it["answer"]), **r}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            acc = sum(T.label(r["pred"], it, "direct") == "correct" for it, r in zip(sub, res)) / len(sub)
            print(f"[{model_name}] {lang}/{cond}: exactitude {acc:.2f}")


# ---------------------------------------------------------------------------
# Glossaire : mots tunisiens généraux (validés par deux locuteurs natifs), ajoutés au prompt
# ---------------------------------------------------------------------------
GL_CONDITIONS = ["gl_direct", "gl_decomp"]


def load_glossary(xlsx_path):
    """Lit le glossaire validé (colonnes : Catégorie, Tunizi, Arabe, Anglais, Correct ?, Correction).
    Garde les lignes marquées « oui » (ou ajoutées et remplies) ; ignore les « non »."""
    import openpyxl
    ws = openpyxl.load_workbook(xlsx_path, data_only=True).active
    pairs = []
    for row in ws.iter_rows(min_row=4, values_only=True):
        cat, tz, ar, en, ok = (list(row) + [None] * 6)[:5]
        if not en or not (tz or ar):
            continue
        if str(ok or "").strip().lower().startswith("non"):
            continue
        corr = (list(row) + [None] * 6)[5]
        vals = []
        for x in [tz, ar, corr]:
            for v in str(x or "").split("/"):
                v = v.strip()
                if v and v not in vals:
                    vals.append(v)
        forms = " / ".join(vals)
        pairs.append(f"{forms} = {str(en).strip()}")
    return pairs


def glossary_note(pairs):
    return "Meaning of common Tunisian words: " + "; ".join(pairs) + ". "


def run_gl(be, model_name, items, out_jsonl, cfg, pairs, langs=FIX_LANGS, conditions=GL_CONDITIONS):
    """Mêmes prompts que direct / decomp, avec le glossaire ajouté à la note de langue."""
    import copy
    already = T.done_keys(out_jsonl)
    cfg0 = copy.copy(cfg); cfg0.sc_samples = 0          # pas d'auto-cohérence ici (coût)
    note = glossary_note(pairs)
    for lang in langs:
        sub = [it for it in items if lang in it["q"]]
        for cond in conditions:
            if (model_name, lang, cond) in already:
                print(f"[{model_name}] {lang}/{cond}: déjà fait")
                continue
            base = cond.split("_", 1)[1]
            orig = T.LANG_NOTE[lang]
            T.LANG_NOTE[lang] = orig + note
            try:
                res = T.run_condition(be, sub, lang, base, cfg0)
            finally:
                T.LANG_NOTE[lang] = orig
            with open(out_jsonl, "a", encoding="utf-8") as f:
                for it, r in zip(sub, res):
                    lab = T.label(r["pred"], it, base)
                    row = {"model": model_name, "lang": lang, "condition": cond, "n": it["n"],
                           "id": it["id"], "type": it["type"], "question": it["q"][lang],
                           "gold": it["answer"], "label": lab, "f1": T.f1(r["pred"], it["answer"]), **r}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            acc = sum(T.label(r["pred"], it, base) == "correct" for it, r in zip(sub, res)) / len(sub)
            print(f"[{model_name}] {lang}/{cond}: exactitude {acc:.2f}")
