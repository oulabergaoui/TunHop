#!/bin/bash
# Recalcule tous les chiffres, tableaux et figures de l'article long sur 250 questions.
# Entrées : res_A.jsonl (1-150, 7B 1-100), resultats_extension2.jsonl (151-250), resultats_extension.jsonl (7B 101-150), resultats_fix.jsonl (optionnel)
set -e
cd "$(dirname "$0")"
P=../paperL
python3 merge150.py res_A.jsonl in/resultats_extension.jsonl in/resultats_extension2.jsonl merged250.jsonl
python3 stats150.py merged250.jsonl > stats_250.txt
cp ../paperA/make_tables.py ./make_tables.py 2>/dev/null || true
python3 make_tables.py merged250.jsonl && cp tables.tex numbers.tex $P/ 2>/dev/null || cp ../paperA/tables.tex ../paperA/numbers.tex $P/
python3 make_tables2.py merged250.jsonl $P/tables2.tex
python3 make_fig2.py merged250.jsonl $P/fig/fig2.pdf
python3 decomp_analysis.py merged250.jsonl > decomp_250.txt
[ -s in/resultats_fix.jsonl ] && python3 make_fix.py merged250.jsonl in/resultats_fix.jsonl $P/tabfix.tex > fix_250.txt || echo "pas encore de résultats de correction"
echo FINI
