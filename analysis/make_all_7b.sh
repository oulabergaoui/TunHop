#!/bin/bash
# Comme make_all.sh, mais garde le 7B sur toutes les questions qui ont les 16 combinaisons (4 versions x 4 conditions).
# Entrées en plus : in/resultats_7b_B_151_250.jsonl et in/resultats_7b_B_101_150.jsonl (compte lamsetfarah8).
set -e
cd "$(dirname "$0")"
P=../paperL
python3 merge150.py res_A.jsonl in/resultats_extension.jsonl in/resultats_extension2.jsonl merged250.jsonl
python3 - << 'PY'
import json
rows=[json.loads(l) for l in open('merged250.jsonl')]
for f in ['in/resultats_7b_B_151_250.jsonl','in/resultats_7b_B_101_150.jsonl']:
    try: rows+= [json.loads(l) for l in open(f)]
    except FileNotFoundError: pass
seen={}; 
for r in rows: seen[(r['model'],r['lang'],r['condition'],int(r['n']))]=r   # sans doublons (le dernier garde)
rows=list(seen.values())
from collections import defaultdict
c=defaultdict(set)
for r in rows:
    if r['model']=='qwen2.5-7b': c[int(r['n'])].add((r['lang'],r['condition']))
full={n for n,s in c.items() if len(s)==16}
keep=[r for r in rows if r['model']!='qwen2.5-7b' or int(r['n']) in full]
open('merged250.jsonl','w').writelines(json.dumps(r,ensure_ascii=False)+'\n' for r in keep)
print(len(keep),'lignes ; 7B complet sur',len(full),'questions')
open('n7b.txt','w').write(str(len(full)))
PY
python3 stats150.py merged250.jsonl > stats_250.txt
python3 make_tables.py merged250.jsonl && cp tables.tex numbers.tex $P/
python3 make_tables2.py merged250.jsonl $P/tables2.tex
python3 make_fig2.py merged250.jsonl $P/fig/fig2.pdf
python3 decomp_analysis.py merged250.jsonl > decomp_250.txt
[ -s in/resultats_fix.jsonl ] && python3 make_fix.py merged250.jsonl in/resultats_fix.jsonl $P/tabfix.tex > fix_250.txt || echo "pas de correction"
echo FINI
