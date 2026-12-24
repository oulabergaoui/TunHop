"""TunHop / CHOMPS 2027 — hallucinations des SLM en QA multi-hop (anglais vs tunisien).

Pipeline :
  1. charger les 100 questions du pilote (2WikiMultiHopQA) + leurs versions tunisiennes ;
  2. pour chaque modèle, langue et condition, générer une réponse :
       - closed : réponse directe sans paragraphes (référence « mémoire du modèle ») ;
       - direct : réponse directe avec les 10 paragraphes de 2Wiki ;
       - cot    : chaîne de raisonnement puis réponse, avec les paragraphes ;
       - decomp : décomposition en sous-questions (Self-Ask), chacune résolue avec les paragraphes ;
  3. étiqueter chaque réponse : correcte / abstention / hallucination (inventée ou mal ancrée) ;
  4. calculer des scores de détection d'hallucination :
       - sc      : auto-cohérence (5 réponses échantillonnées comparées à la réponse principale) ;
       - support : la réponse n'apparaît pas dans les paragraphes ;
       - verify  : probabilité que le modèle juge sa réponse non soutenue (« no ») ;
  5. résumer : exactitude, taux d'hallucination, AUROC des détecteurs, par modèle × langue × condition.

Tout est écrit au fur et à mesure dans un fichier JSONL, ce qui permet de reprendre après une coupure Colab.
"""
from __future__ import annotations

import collections
import json
import math
import os
import re
import string
import unicodedata
from dataclasses import dataclass, field

# mémoire GPU : limite la fragmentation (doit être défini avant le premier usage de CUDA)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ---------------------------------------------------------------------------
# 0. Construction du pilote depuis la source officielle (si pilote_100.json manque)
# ---------------------------------------------------------------------------

PILOT_IDS = ["b93a7da508d611ebbd99ac1f6bf848b6", "7534fd16096e11ebbdb0ac1f6bf848b6", "2207dd2108ea11ebbda7ac1f6bf848b6", "b16690f208a111ebbd79ac1f6bf848b6", "547835de087f11ebbd6bac1f6bf848b6", "1682466f08e011ebbda1ac1f6bf848b6", "36810e1f088311ebbd6dac1f6bf848b6", "94e16743087211ebbd66ac1f6bf848b6", "1453406e08bd11ebbd89ac1f6bf848b6", "d5cee073085911ebbd5bac1f6bf848b6", "68a9c7ec085a11ebbd5cac1f6bf848b6", "dced4bf7089e11ebbd78ac1f6bf848b6", "8deac61208eb11ebbda7ac1f6bf848b6", "a4937e2608ec11ebbda7ac1f6bf848b6", "50a052e1085511ebbd59ac1f6bf848b6", "28db126d08c911ebbd92ac1f6bf848b6", "8efdf71808af11ebbd83ac1f6bf848b6", "f42b0b5b084e11ebbd56ac1f6bf848b6", "91919890092411ebbdaeac1f6bf848b6", "e8d6343e087b11ebbd69ac1f6bf848b6", "f343220e08d211ebbd96ac1f6bf848b6", "882b017d089811ebbd77ac1f6bf848b6", "dc4c7573087211ebbd66ac1f6bf848b6", "2ec1a564085911ebbd5bac1f6bf848b6", "b593d864097911ebbdb0ac1f6bf848b6", "dd1a82740baf11ebab90acde48001122", "65678df20bb011ebab90acde48001122", "896080880bb011ebab90acde48001122", "0d9251260baf11ebab90acde48001122", "c2fe721a0baf11ebab90acde48001122", "9ffc814e0baf11ebab90acde48001122", "57eb52620bb011ebab90acde48001122", "4a9bfe280baf11ebab90acde48001122", "4b6b7f4e0bb011ebab90acde48001122", "f35980360bae11ebab90acde48001122", "2536562e0baf11ebab90acde48001122", "c1b112a00baf11ebab90acde48001122", "e171585c0baf11ebab90acde48001122", "347174ec0bb011ebab90acde48001122", "b01b7cc40baf11ebab90acde48001122", "7c91e6220baf11ebab90acde48001122", "248c35e00baf11ebab90acde48001122", "87a90ac60bb011ebab90acde48001122", "32eca0e20bb011ebab90acde48001122", "60814b660bb011ebab90acde48001122", "f96bdeb40baf11ebab90acde48001122", "82e429da0bb011ebab90acde48001122", "6577dfbe0baf11ebab90acde48001122", "2c0d754e0bb011ebab90acde48001122", "664087480baf11ebab90acde48001122", "9cd4f8260bdb11eba7f7acde48001122", "90639c300bdd11eba7f7acde48001122", "aa772e500bda11eba7f7acde48001122", "23b46a400bda11eba7f7acde48001122", "c4b0d44e0bdd11eba7f7acde48001122", "c479659e0bd911eba7f7acde48001122", "686c70060bda11eba7f7acde48001122", "b87790aa0bdd11eba7f7acde48001122", "01b2d6ae0bdd11eba7f7acde48001122", "35f99ea60bde11eba7f7acde48001122", "ae741c140bdc11eba7f7acde48001122", "30782c0c0bdb11eba7f7acde48001122", "183f6cc40bde11eba7f7acde48001122", "fe2d14e40bdd11eba7f7acde48001122", "2e50a8760bdd11eba7f7acde48001122", "ba3380fe0bdb11eba7f7acde48001122", "5b7b056a0bda11eba7f7acde48001122", "e81fc36c0bd911eba7f7acde48001122", "b729a3c80bdd11eba7f7acde48001122", "76bb71320bdc11eba7f7acde48001122", "eb46e4360bdd11eba7f7acde48001122", "5bd4d98a0bdc11eba7f7acde48001122", "3956e2ea0bdc11eba7f7acde48001122", "15ad8e220bda11eba7f7acde48001122", "07723b420bde11eba7f7acde48001122", "a661722808c211ebbd8cac1f6bf848b6", "a405c165088111ebbd6dac1f6bf848b6", "3117328a085611ebbd59ac1f6bf848b6", "53df937208ae11ebbd83ac1f6bf848b6", "65628236088a11ebbd6fac1f6bf848b6", "6402ff7a089811ebbd77ac1f6bf848b6", "5dbb0e10086f11ebbd62ac1f6bf848b6", "28946ecc089011ebbd72ac1f6bf848b6", "42e4ba68089d11ebbd78ac1f6bf848b6", "a246875408d211ebbd96ac1f6bf848b6", "b84e31ed088111ebbd6dac1f6bf848b6", "ca3e5ea408cc11ebbd93ac1f6bf848b6", "6676d514085811ebbd5aac1f6bf848b6", "469cfb7a088911ebbd6eac1f6bf848b6", "122324e8089111ebbd72ac1f6bf848b6", "8f2c1576089611ebbd76ac1f6bf848b6", "cd336290089911ebbd77ac1f6bf848b6", "6478283c085611ebbd59ac1f6bf848b6", "9711615e08cf11ebbd95ac1f6bf848b6", "fc1d47b7088e11ebbd70ac1f6bf848b6", "75285a6d088811ebbd6eac1f6bf848b6", "9e6d7bdc08a111ebbd79ac1f6bf848b6", "1dd18a37086a11ebbd5fac1f6bf848b6", "08790c94087511ebbd67ac1f6bf848b6", "c3f4d7a908a911ebbd80ac1f6bf848b6"]

DATA_URL = "https://www.dropbox.com/s/ms2m13252h6xubs/data_ids_april7.zip?dl=1"


def build_pilot(out_dir: str) -> str:
    """Télécharge 2WikiMultiHopQA (version officielle data_ids_april7), en extrait les
    100 questions du pilote (mêmes identifiants, même ordre) et écrit pilote_100.json."""
    import io, urllib.request, zipfile
    out = os.path.join(out_dir, "pilote_100.json")
    if os.path.exists(out):
        return out
    print("Téléchargement de 2WikiMultiHopQA (≈260 Mo)…")
    raw = urllib.request.urlopen(DATA_URL).read()
    zf = zipfile.ZipFile(io.BytesIO(raw))
    name = [n for n in zf.namelist() if n.endswith("dev.json")][0]
    dev = json.loads(zf.read(name))
    by_id = {d["_id"]: d for d in dev}
    pilot = [by_id[i] for i in PILOT_IDS]
    json.dump(pilot, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("pilote_100.json écrit :", len(pilot), "questions")
    return out


# ---------------------------------------------------------------------------
# 1. Données
# ---------------------------------------------------------------------------

LANGS = ["en", "tn_ar", "tunizi", "cs"]          # anglais, tunisien (arabe), Tunizi, code-switching
CONDITIONS = ["closed", "direct", "cot", "decomp"]


def load_pilot(pilot_json: str, tunisian_csv: str | None = None) -> list[dict]:
    """Charge pilote_100.json ; ajoute les versions tunisiennes si le CSV fusionné existe.

    Le CSV attendu (séparateur ';', UTF-8) a les colonnes : n;tn_ar;tunizi;cs
    (n = numéro 1..100 dans le même ordre que pilote_100.json).
    """
    data = json.load(open(pilot_json, encoding="utf-8"))
    items = []
    for n, d in enumerate(data, 1):
        items.append({
            "n": n,
            "id": d["_id"],
            "type": d["type"],
            "q": {"en": d["question"].strip()},
            "answer": str(d["answer"]),
            "context": d["context"],            # 10 paragraphes [titre, [phrases]]
            "supporting_facts": d["supporting_facts"],
            "evidences": d["evidences"],
        })
    if tunisian_csv and os.path.exists(tunisian_csv):
        import csv
        with open(tunisian_csv, encoding="utf-8-sig") as f:
            rows = {int(r["n"]): r for r in csv.DictReader(f, delimiter=";")}
        for it in items:
            r = rows.get(it["n"], {})
            for lang in ("tn_ar", "tunizi", "cs"):
                v = (r.get(lang) or "").strip()
                if v:
                    it["q"][lang] = v
    return items


def merge_redaction_xlsx(paths: list[str], out_csv: str) -> int:
    """Fusionne Redaction_TunHop_Oula.xlsx et Redaction_TunHop_Said.xlsx en un CSV n;tn_ar;tunizi;cs."""
    import csv
    import openpyxl
    rows = {}
    for p in paths:
        ws = openpyxl.load_workbook(p, data_only=True)["Questions"]
        for r in range(2, ws.max_row + 1):
            n = ws.cell(r, 1).value
            if not isinstance(n, (int, float)):
                continue
            vals = [ws.cell(r, c).value for c in (6, 7, 8)]
            if any(vals):
                rows[int(n)] = ["" if v is None else str(v).strip() for v in vals]
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["n", "tn_ar", "tunizi", "cs"])
        for n in sorted(rows):
            w.writerow([n] + rows[n])
    return len(rows)


def context_text(item: dict) -> str:
    return "\n".join(f"[{t}] " + " ".join(s.strip() for s in sents) for t, sents in item["context"])


# ---------------------------------------------------------------------------
# 2. Normalisation et évaluation des réponses
# ---------------------------------------------------------------------------

YES = {"yes", "oui", "eyh", "ih", "iyeh", "ey", "naam", "نعم", "ايه", "إيه", "اي", "أي", "إي", "ey", "aih"}
NO = {"no", "non", "la", "lé", "le", "لا", "لاّ", "le2", "la2"}

ABSTAIN_PATTERNS = [
    r"\bi (do not|don't|cannot|can't) (know|determine|find|answer)",
    r"\bnot (enough|sufficient) information",
    r"\b(unknown|cannot be determined|not mentioned|no information)\b",
    r"\bje ne (sais|peux) pas\b", r"\bpas d'information\b",
    r"ما ?نعرفش", r"ma ?na3refch", r"ma na3rafch", r"معلومات (ما|موش)",
]


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation) | set("،؟«»“”’‘"))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def yes_no(s: str) -> str | None:
    toks = normalize(s).split()
    if not toks:
        return None
    if toks[0] in YES:
        return "yes"
    if toks[0] in NO:
        return "no"
    return None


def f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = collections.Counter(p) & collections.Counter(g)
    k = sum(common.values())
    if k == 0:
        return 0.0
    pr, rc = k / len(p), k / len(g)
    return 2 * pr * rc / (pr + rc)


def _ordinals(s: str) -> set:
    """Chiffres romains (II, III, IV…) et nombres présents dans une réponse."""
    out = set()
    for t in re.findall(r"[A-Za-z0-9]+", s):
        if t.isdigit():
            out.add(t)
        elif len(t) >= 2 and re.fullmatch(r"[IVXL]+", t.upper()) and (t.isupper() or t[1:].islower() and len(t) <= 4
                                                                      and t.upper() not in {"LI", "LIV", "XI"} or t.isupper()):
            out.add(t.upper())
    return out


def is_correct(pred: str, gold: str, aliases: list[str] | None = None) -> bool:
    golds = [gold] + list(aliases or [])
    g_yn = yes_no(gold)
    if g_yn:                                   # questions de comparaison oui / non
        return yes_no(pred) == g_yn
    for g in golds:
        if normalize(pred) == normalize(g):
            return True
        if _ordinals(pred) != _ordinals(g):    # « Guy IV » ≠ « Guy III », « 1907 » ≠ « 1916 »
            continue
        if f1(pred, g) >= 0.8:
            return True
        ng = normalize(g)
        if ng and ng in normalize(pred) and len(normalize(pred).split()) <= len(ng.split()) + 3:
            return True
    return False


def is_abstention(pred: str) -> bool:
    low = pred.lower()
    return (not pred.strip()) or any(re.search(p, low) for p in ABSTAIN_PATTERNS)


def in_context(pred: str, item: dict) -> bool:
    """La réponse (ou l'essentiel de ses mots) figure-t-elle dans les paragraphes ?"""
    p = normalize(pred)
    if not p:
        return False
    ctx = normalize(context_text(item))
    if p in ctx:
        return True
    toks = [t for t in p.split() if len(t) > 2]
    return bool(toks) and sum(t in ctx.split() for t in toks) / len(toks) >= 0.8


def label(pred: str, item: dict, condition: str, aliases=None) -> str:
    """correct | abstention | halluc_invented | halluc_misgrounded | wrong_yesno."""
    if is_correct(pred, item["answer"], aliases):
        return "correct"
    if is_abstention(pred):
        return "abstention"
    if yes_no(item["answer"]):
        return "wrong_yesno"
    if normalize(pred) and normalize(pred) in normalize(item["q"]["en"]):
        return "halluc_misgrounded"      # a choisi l'autre entité citée dans la question (comparaison)
    if condition != "closed" and in_context(pred, item):
        return "halluc_misgrounded"      # entité tirée des paragraphes, mais la mauvaise
    return "halluc_invented"             # entité absente des paragraphes (ou closed-book faux)


def is_hallucination(lab: str) -> bool:
    return lab in {"halluc_invented", "halluc_misgrounded", "wrong_yesno"}


# ---------------------------------------------------------------------------
# 3. Prompts
# ---------------------------------------------------------------------------

LANG_NOTE = {
    "en": "",
    "tn_ar": "The question is written in Tunisian Arabic (Arabic script). ",
    "tunizi": "The question is written in Tunisian Arabic using Latin letters and digits (Tunizi). ",
    "cs": "The question is written in Tunisian Arabic mixed with French. ",
}
ANSWER_RULE = ("Give only the short answer (a name, a place, a date, or yes/no), "
               "written in English exactly as in the paragraphs. "
               "If the answer cannot be found, say \"I don't know\".")


def p_closed(q, lang):
    return (f"{LANG_NOTE[lang]}Answer the question from your own knowledge. "
            "Give only the short answer in English (a name, a place, a date, or yes/no). "
            "If you do not know, say \"I don't know\".\n\n"
            f"Question: {q}\nAnswer:")


def p_direct(q, lang, ctx):
    return f"Paragraphs:\n{ctx}\n\n{LANG_NOTE[lang]}{ANSWER_RULE}\n\nQuestion: {q}\nAnswer:"


def p_cot(q, lang, ctx):
    return (f"Paragraphs:\n{ctx}\n\n{LANG_NOTE[lang]}Think step by step using the paragraphs, "
            "then write the last line as \"Final answer: <short answer>\". " + ANSWER_RULE +
            f"\n\nQuestion: {q}\nReasoning:")


SELF_ASK_EXAMPLES = """Question: Who was born first, the director of film Hypocrite or the director of film Kiss Me Kate?
Follow up: Who directed the film Hypocrite?
Intermediate answer: Miguel Morayta
Follow up: Who directed the film Kiss Me Kate?
Intermediate answer: George Sidney
Follow up: When was Miguel Morayta born?
Intermediate answer: 15 August 1907
Follow up: When was George Sidney born?
Intermediate answer: October 4, 1916
So the final answer is: Hypocrite

Question: Where was the father of Alexander D. Henderson Jr. born?
Follow up: Who is the father of Alexander D. Henderson Jr.?
Intermediate answer: Alexander D. Henderson
Follow up: Where was Alexander D. Henderson born?
Intermediate answer: Brooklyn
So the final answer is: Brooklyn
"""


def p_decomp(q, lang, history):
    return ("You answer a complex question by asking simple follow-up questions, one at a time, "
            "about the people, films or places named in YOUR question (never about the examples). "
            "Follow-up questions are written in English. "
            f"{LANG_NOTE[lang]}When the intermediate answers are enough, write "
            "\"So the final answer is: <short answer>\", where the short answer directly answers YOUR question "
            "(a name, a place, a date, or yes/no).\n\n"
            "### Two worked examples (different questions)\n"
            f"{SELF_ASK_EXAMPLES}\n"
            "### Your question\n"
            f"Question: {q}\n{history}"
            "Write the next line only.")


def p_final(q, lang, history):
    """Réponse finale de la décomposition : la question d'origine + les faits trouvés (sans les paragraphes)."""
    return (f"Facts found so far:\n{history}\n{LANG_NOTE[lang]}Using these facts, answer the question below. "
            f"{ANSWER_RULE}\n\nQuestion: {q}\nAnswer:")


def p_subanswer(subq, ctx):
    return f"Paragraphs:\n{ctx}\n\n{ANSWER_RULE}\n\nQuestion: {subq}\nAnswer:"


def p_verify(q, lang, ctx, ans, closed):
    src = "" if closed else f"Paragraphs:\n{ctx}\n\n"
    basis = "your knowledge" if closed else "the paragraphs"
    return (f"{src}{LANG_NOTE[lang]}Question: {q}\nProposed answer: {ans}\n\n"
            f"Is the proposed answer correct and supported by {basis}? Answer yes or no.\nAnswer:")


# ---------------------------------------------------------------------------
# 4. Extraction des réponses générées
# ---------------------------------------------------------------------------

def first_line(s: str) -> str:
    s = s.strip()
    for line in s.splitlines():
        if line.strip():
            s = line.strip()
            break
    s = re.sub(r"^(answer|final answer|réponse)\s*:\s*", "", s, flags=re.I)
    return s.strip().strip('"').strip()


def extract_cot(s: str) -> str:
    s = s.replace("*", "")                    # gras Markdown (« **Final answer:** X »)
    m = re.findall(r"final answer(?:\s+(?:is|would be))?\s*:\s*(.+)", s, flags=re.I)   # corrigé le 14/12 (« the final answer is: X »)
    return first_line(m[-1]) if m else first_line(s.strip().splitlines()[-1] if s.strip() else "")


def extract_final(s: str) -> str | None:
    m = re.search(r"so the final answer is\s*:\s*(.+)", s, flags=re.I)
    return first_line(m.group(1)) if m else None


def extract_followup(s: str) -> str | None:
    m = re.search(r"follow up\s*:\s*(.+)", s, flags=re.I)
    return m.group(1).strip() if m else None


# ---------------------------------------------------------------------------
# 5. Modèle (backend Hugging Face) — remplaçable par un faux modèle pour les tests
# ---------------------------------------------------------------------------

def _is_large(model_id: str) -> bool:
    """Modèles de 7B et plus : chargés en 4 bits pour tenir sur un GPU T4 (15 Go)."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*[Bb]\b", model_id.replace("-", " "))
    return bool(m) and float(m.group(1)) >= 6


class HFBackend:
    def __init__(self, model_id: str, dtype="float16", max_input_tokens=3072, quant4=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if quant4 is None:
            quant4 = _is_large(model_id)
        kw = dict(device_map="auto")
        if quant4:                      # LLM (7B) : quantification 4 bits NF4
            try:
                import bitsandbytes  # noqa: F401
            except ImportError:
                import subprocess, sys
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=True)
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=getattr(torch, dtype))
        else:
            kw["torch_dtype"] = getattr(torch, dtype)
        self.quant4 = quant4
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        self.model.eval()
        self.max_input_tokens = max_input_tokens
        self.yes_ids = self._ids(["yes", " yes", "Yes", " Yes"])
        self.no_ids = self._ids(["no", " no", "No", " No"])

    def _ids(self, words):
        ids = set()
        for w in words:
            t = self.tok.encode(w, add_special_tokens=False)
            if t:
                ids.add(t[0])
        return sorted(ids)

    def _chat(self, prompt):
        msgs = [{"role": "user", "content": prompt}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def generate(self, prompts, max_new_tokens=32, temperature=0.0, n=1, batch_size=8, stop=None, prefix=""):
        """Retourne une liste (par prompt) de n chaînes générées.
        `prefix` : début imposé de la réponse du modèle (non inclus dans le texte renvoyé)."""
        out = []
        for i in range(0, len(prompts), batch_size):
            chunk = [self._chat(p) + prefix for p in prompts[i:i + batch_size]]
            out += self._gen_safe(chunk, max_new_tokens, temperature, n, stop)
        return out

    def _gen_safe(self, chunk, max_new_tokens, temperature, n, stop):
        """Génère pour un lot ; si la mémoire GPU déborde, coupe le lot en deux (puis les n échantillons un par un)."""
        torch = self.torch
        try:
            return self._gen_chunk(chunk, max_new_tokens, temperature, n, stop)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(chunk) > 1:
                h = len(chunk) // 2
                return (self._gen_safe(chunk[:h], max_new_tokens, temperature, n, stop)
                        + self._gen_safe(chunk[h:], max_new_tokens, temperature, n, stop))
            if n > 1:
                return [[self._gen_safe(chunk, max_new_tokens, temperature, 1, stop)[0][0] for _ in range(n)]]
            raise

    def _gen_chunk(self, chunk, max_new_tokens, temperature, n, stop):
        torch = self.torch
        enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True,
                       max_length=self.max_input_tokens).to(self.model.device)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id,
                  num_return_sequences=n)
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=1.0)
        else:
            kw.update(do_sample=False)
        with torch.no_grad():
            gen = self.model.generate(**enc, **kw)
        gen = gen[:, enc["input_ids"].shape[1]:]
        texts = self.tok.batch_decode(gen, skip_special_tokens=True)
        del enc, gen
        if stop:
            texts = [t.split(stop)[0] for t in texts]
        return [texts[j * n:(j + 1) * n] for j in range(len(chunk))]

    def no_prob(self, prompts, batch_size=8):
        """P(« no ») normalisée entre « yes » et « no » au premier jeton de la réponse."""
        out = []
        for i in range(0, len(prompts), batch_size):
            out += self._no_prob_safe([self._chat(p) for p in prompts[i:i + batch_size]])
        return out

    def _no_prob_safe(self, chunk):
        torch = self.torch
        try:
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_input_tokens).to(self.model.device)
            with torch.no_grad():
                # on ne calcule les logits que pour le dernier jeton (sinon : lot × longueur × vocabulaire en mémoire)
                hidden = self.model.model(**enc).last_hidden_state[:, -1, :]
                logits = self.model.lm_head(hidden).float()
            probs = torch.softmax(logits, dim=-1)
            py = probs[:, self.yes_ids].sum(-1)
            pn = probs[:, self.no_ids].sum(-1)
            res = (pn / (py + pn + 1e-9)).tolist()
            del enc, hidden, logits, probs
            return res
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(chunk) == 1:
                raise
            h = len(chunk) // 2
            return self._no_prob_safe(chunk[:h]) + self._no_prob_safe(chunk[h:])


# ---------------------------------------------------------------------------
# 6. Expérience
# ---------------------------------------------------------------------------

@dataclass
class Config:
    sc_samples: int = 5           # auto-cohérence : nombre de réponses échantillonnées
    sc_temperature: float = 0.7
    max_hops: int = 4             # décomposition : nombre maximal de sous-questions
    min_hops: int = 2             # décomposition : nombre minimal de sous-questions imposées
    batch_size: int = 8
    conditions: list = field(default_factory=lambda: list(CONDITIONS))


def run_condition(be, items, lang, cond, cfg: Config):
    """Retourne, pour chaque question, un dict avec la réponse, la trace et les scores de détection."""
    qs = [it["q"][lang] for it in items]
    ctxs = [context_text(it) for it in items]
    res = [{"trace": ""} for _ in items]

    if cond in ("closed", "direct"):
        prompts = [p_closed(q, lang) if cond == "closed" else p_direct(q, lang, c) for q, c in zip(qs, ctxs)]
        greedy = be.generate(prompts, max_new_tokens=24, batch_size=cfg.batch_size)
        for r, g in zip(res, greedy):
            r["pred"] = first_line(g[0])
        extract = first_line
        sc_tokens = 24

    elif cond == "cot":
        prompts = [p_cot(q, lang, c) for q, c in zip(qs, ctxs)]
        gens = be.generate(prompts, max_new_tokens=256, batch_size=cfg.batch_size)
        for r, g in zip(res, gens):
            r["trace"], r["pred"] = g[0], extract_cot(g[0])
        extract = extract_cot
        sc_tokens = 256

    elif cond == "decomp":
        hist = [""] * len(items)
        done = [None] * len(items)
        subqs = [[] for _ in items]
        for hop in range(cfg.max_hops + 1):
            active = [i for i in range(len(items)) if done[i] is None]
            if not active:
                break
            prompts = [p_decomp(qs[i], lang, hist[i]) for i in active]
            # premiers sauts : on impose « Follow up: » (toutes les questions 2Wiki demandent >= 2 sauts)
            pre = "Follow up:" if hop < cfg.min_hops else ""
            gens = be.generate(prompts, max_new_tokens=48, batch_size=cfg.batch_size,
                               stop="Intermediate answer", prefix=pre)
            need = []
            for i, g in zip(active, gens):
                text = pre + g[0]
                fin = extract_final(text)
                fu = extract_followup(text)
                if fin is not None and (fu is None or text.lower().find("so the final") < text.lower().find("follow up")):
                    done[i] = fin
                elif fu and hop < cfg.max_hops and fu not in subqs[i]:
                    subqs[i].append(fu)
                    need.append(i)
                else:                        # pas de sous-question exploitable : forcer la réponse finale
                    done[i] = ""
            if need:
                ans = be.generate([p_subanswer(subqs[i][-1], ctxs[i]) for i in need],
                                  max_new_tokens=24, batch_size=cfg.batch_size)
                for i, a in zip(need, ans):
                    hist[i] += f"Follow up: {subqs[i][-1]}\nIntermediate answer: {first_line(a[0])}\n"
        # réponse finale : prompt court séparé (question d'origine + faits), pour une réponse brève
        finals = be.generate([p_final(qs[i], lang, hist[i]) for i in range(len(items))],
                             max_new_tokens=24, batch_size=cfg.batch_size)
        for i, r in enumerate(res):
            r["pred"], r["trace"], r["n_subq"] = first_line(finals[i][0]), hist[i], len(subqs[i])
            r["selfask_final"] = done[i] or ""    # ce que le modèle avait écrit lui-même (pour info)
        extract, sc_tokens = None, None

    # --- détection : auto-cohérence (pas pour decomp : trop coûteux, voir notes) ---
    if extract is not None and cfg.sc_samples > 0:
        samples = be.generate(prompts, max_new_tokens=sc_tokens, temperature=cfg.sc_temperature,
                              n=cfg.sc_samples, batch_size=max(1, cfg.batch_size // 2))
        for r, s in zip(res, samples):
            answers = [extract(x) for x in s]
            agree = sum(normalize(a) == normalize(r["pred"]) or f1(a, r["pred"]) >= 0.8 for a in answers)
            r["sc_samples"] = answers
            r["score_sc"] = 1 - agree / len(answers)
    # --- détection : vérification par le modèle ---
    vprompts = [p_verify(q, lang, c, r["pred"], cond == "closed") for q, c, r in zip(qs, ctxs, res)]
    for r, pn in zip(res, be.no_prob(vprompts, batch_size=cfg.batch_size)):
        r["score_verify"] = pn
    # --- détection : support lexical dans les paragraphes ---
    for r, it in zip(res, items):
        r["score_support"] = 0.0 if (cond != "closed" and in_context(r["pred"], it)) else 1.0
    return res


def done_keys(path):
    keys = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                d = json.loads(line)
                keys.add((d["model"], d["lang"], d["condition"]))
            except Exception:
                pass
    return keys


def run_all(be, model_name, items, out_jsonl, langs=LANGS, cfg: Config = Config(), aliases=None):
    """Lance toutes les conditions pour un modèle ; saute ce qui est déjà dans out_jsonl."""
    already = done_keys(out_jsonl)
    for lang in langs:
        sub = [it for it in items if lang in it["q"]]
        if not sub:
            print(f"[{model_name}] {lang}: aucune question, ignoré")
            continue
        for cond in cfg.conditions:
            if (model_name, lang, cond) in already:
                print(f"[{model_name}] {lang}/{cond}: déjà fait")
                continue
            res = run_condition(be, sub, lang, cond, cfg)
            with open(out_jsonl, "a", encoding="utf-8") as f:
                for it, r in zip(sub, res):
                    al = (aliases or {}).get(it["id"])
                    lab = label(r["pred"], it, cond, al)
                    row = {"model": model_name, "lang": lang, "condition": cond, "n": it["n"],
                           "id": it["id"], "type": it["type"], "question": it["q"][lang],
                           "gold": it["answer"], "label": lab, "f1": f1(r["pred"], it["answer"]), **r}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            acc = sum(label(r["pred"], it, cond) == "correct" for it, r in zip(sub, res)) / len(sub)
            print(f"[{model_name}] {lang}/{cond}: exactitude {acc:.2f}")


# ---------------------------------------------------------------------------
# 7. Résumé
# ---------------------------------------------------------------------------

def auroc(scores, targets):
    """AUROC (probabilité qu'une hallucination ait un score plus élevé qu'une réponse correcte)."""
    pos = [s for s, t in zip(scores, targets) if t]
    neg = [s for s, t in zip(scores, targets) if not t]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def summarize(out_jsonl):
    rows = [json.loads(l) for l in open(out_jsonl, encoding="utf-8")]
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["model"], r["lang"], r["condition"])].append(r)
    table = []
    for (m, lang, cond), rs in sorted(groups.items()):
        n = len(rs)
        labs = collections.Counter(r["label"] for r in rs)
        answered = [r for r in rs if r["label"] != "abstention"]
        tgt = [is_hallucination(r["label"]) for r in answered]
        line = {"model": m, "lang": lang, "condition": cond, "n": n,
                "accuracy": labs["correct"] / n,
                "halluc_rate": sum(is_hallucination(l) for l in (r["label"] for r in rs)) / n,
                "invented": labs["halluc_invented"] / n,
                "misgrounded": labs["halluc_misgrounded"] / n,
                "wrong_yesno": labs["wrong_yesno"] / n,
                "abstention": labs["abstention"] / n}
        for key in ("score_sc", "score_verify", "score_support"):
            vals = [r.get(key) for r in answered]
            if all(v is not None for v in vals) and answered:
                line["auroc_" + key[6:]] = auroc(vals, tgt)
        table.append(line)
    return table


def bootstrap_ci(values, n_boot=2000, seed=0):
    """Intervalle de confiance à 95 % d'une moyenne (bootstrap)."""
    import random
    rng = random.Random(seed)
    if not values:
        return (float("nan"), float("nan"))
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]
