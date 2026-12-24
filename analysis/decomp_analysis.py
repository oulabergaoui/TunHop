import json, re, collections
import sys
r=[json.loads(l) for l in open(sys.argv[1] if len(sys.argv)>1 else 'res_A.jsonl') if l.strip()]
D=[x for x in r if x['condition']=='decomp']
UNK=re.compile(r"(i don'?t know|unknown|not (?:mentioned|provided|available|given|specified|found)|no information|cannot (?:be )?determine|not enough|n/?a\b|ma na3rafch|منعرفش|لا أعرف)",re.I)
AR=re.compile(r'[؀-ۿ]')
EN=set("who what when where which is was the of born did director film directed".split())
def parse(tr):
    fu=re.findall(r'Follow up:\s*(.*)',tr); ia=re.findall(r'Intermediate answer:\s*(.*)',tr)
    return fu,ia
def sublang(s):
    if AR.search(s): return 'arabic'
    w=re.findall(r"[a-z']+",s.lower())
    return 'english' if sum(x in EN for x in w)>=2 else 'other'
rows=collections.defaultdict(lambda: collections.Counter())
for x in D:
    grp='7B' if x['model']=='qwen2.5-7b' else 'SLM'
    k=(grp,x['lang']); c=rows[k]
    fu,ia=parse(x.get('trace') or '')
    c['n']+=1
    c['no_subq']+= (len(fu)==0)
    if fu:
        c['has_subq']+=1
        c['first_unk']+= bool(ia and UNK.search(ia[0]))
        c['any_unk']+= any(UNK.search(a) for a in ia)
        c['sub_en']+= sublang(fu[0])=='english'
        c['sub_ar']+= sublang(fu[0])=='arabic'
        c['n_subq']+=len(fu)
    c[x['label']]+=1
    if fu and any(UNK.search(a) for a in ia) and x['label']=='abstention': c['unk_and_abst']+=1
for k in sorted(rows):
    c=rows[k]; h=max(c['has_subq'],1)
    print(k, f"n={c['n']} nosub={c['no_subq']} meanSubQ={c['n_subq']/h:.2f} firstUNK={100*c['first_unk']/h:.0f}% anyUNK={100*c['any_unk']/h:.0f}% subEN={100*c['sub_en']/h:.0f}% subAR={100*c['sub_ar']/h:.0f}% abst={100*c['abstention']/c['n']:.0f}% correct={100*c['correct']/c['n']:.0f}% unk&abst={c['unk_and_abst']}")
# per model SLM
print()
pm=collections.defaultdict(lambda: collections.Counter())
for x in D:
    fu,ia=parse(x.get('trace') or '')
    c=pm[(x['model'],x['lang'])]; c['n']+=1
    if fu: c['h']+=1; c['en']+=sublang(fu[0])=='english'; c['fu']+=bool(ia and UNK.search(ia[0]))
for k in sorted(pm): c=pm[k]; h=max(c['h'],1); print(k,c['n'],c['h'],f"subEN={100*c['en']/h:.0f}% firstUNK={100*c['fu']/h:.0f}%")
print("\n--- entity preservation in sub-questions ---")
enq={x['n']:x['question'] for x in r if x['lang']=='en' and x['condition']=='decomp'}
STOP=set("Who What When Where Which Is Was Are Did Do The A An In Of".split())
def ents(q): return {w for w in re.findall(r"\b[A-Z][a-zA-Z\-']{2,}",q) if w not in STOP}
pe=collections.defaultdict(lambda:[0,0])
for x in D:
    fu,_=parse(x.get('trace') or '')
    E=ents(enq.get(x['n'],''))
    if not E or not fu: continue
    s=' '.join(fu)
    grp='7B' if x['model']=='qwen2.5-7b' else 'SLM'
    pe[(grp,x['lang'])][0]+=sum(e in s for e in E); pe[(grp,x['lang'])][1]+=len(E)
for k in sorted(pe): a,b=pe[k]; print(k, f"{100*a/b:.0f}% of English entity words found in sub-questions")
# accuracy conditional on first hop unknown vs known (SLM)
print("\n--- correct rate by first-hop status (all models pooled) ---")
cc=collections.defaultdict(lambda:[0,0])
for x in D:
    fu,ia=parse(x.get('trace') or '')
    st='firstUNK' if ia and UNK.search(ia[0]) else 'firstOK'
    cc[(x['lang'],st)][0]+=x['label']=='correct'; cc[(x['lang'],st)][1]+=1
for k in sorted(cc): a,b=cc[k]; print(k,b,f"correct={100*a/b:.0f}%")
print("\n--- outcome of chains where NO intermediate answer is unknown ---")
oc=collections.defaultdict(collections.Counter)
for x in D:
    fu,ia=parse(x.get('trace') or '')
    if not ia or any(UNK.search(a) for a in ia): continue
    grp='7B' if x['model']=='qwen2.5-7b' else 'SLM'
    oc[(grp,x['lang'])][x['label']]+=1
for k in sorted(oc):
    c=oc[k]; t=sum(c.values()); print(k,t,{l:f"{100*v/t:.0f}%" for l,v in c.most_common()})
print("\n--- comparison/yes-no answers given as a date or other non-entity (final step loses the question) ---")
DATE=re.compile(r'\b(1[0-9]{3}|20[0-2][0-9])\b')
dd=collections.defaultdict(lambda:[0,0])
for x in D:
    if x['type'] not in ('comparison','bridge_comparison'): continue
    grp='7B' if x['model']=='qwen2.5-7b' else 'SLM'
    dd[(grp,x['lang'])][1]+=1
    if DATE.search(x['pred'] or '') and not DATE.search(x['gold']): dd[(grp,x['lang'])][0]+=1
for k in sorted(dd): a,b=dd[k]; print(k,b,f"date-instead-of-name={100*a/b:.0f}%")
