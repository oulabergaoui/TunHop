# Partie B du 7B (v2 : reprend les fichiers B2 avant de commencer) : envoi sur Drive après chaque condition
import gc, torch, time
OUT2 = f'{DIR}/resultats_7b_B2_151_250.jsonl'; OUT1 = f'{DIR}/resultats_7b_B2_101_150.jsonl'
for _n in ['resultats_7b_B2_151_250.jsonl', 'resultats_7b_B2_101_150.jsonl']:
    print(_n, 'récupéré :', get(_n))   # reprendre ce qui est déjà fait
open(OUT2, 'a').close(); open(OUT1, 'a').close()
def _put_retry(name):
    for k in range(6):
        try:
            globals()['svc'] = build('drive', 'v3'); return put(name)
        except Exception as e:
            print('upload retry', k, e); time.sleep(30)
    print('UPLOAD FAILED', name)
for name in RUN_MODELS:
    print('=====', name)
    be = T.HFBackend(MODELS[name])
    print('mémoire GPU après chargement : %.1f GB' % (torch.cuda.memory_allocated() / 1e9))
    for lang in LANGS:
        for cond in CONDITIONS:
            cfg = T.Config(conditions=[cond], batch_size=1)
            T.run_all(be, name, items2, OUT2, langs=[lang], aliases={}, cfg=cfg)
            _put_retry('resultats_7b_B2_151_250.jsonl')
            T.run_all(be, name, items1, OUT1, langs=[lang], aliases={}, cfg=cfg)
            _put_retry('resultats_7b_B2_101_150.jsonl')
    del be; gc.collect(); torch.cuda.empty_cache()
print('TERMINÉ')
