# 7B partie A (ola145) : TN-Arab : envoi sur Drive après chaque condition
import gc, torch, time
def _put_retry(name):
    for k in range(6):
        try:
            globals()['svc'] = build('drive', 'v3'); return put(name)
        except Exception as e:
            print('upload retry', k, e); time.sleep(30)
    print('UPLOAD FAILED', name)
LANGS = ['tn_ar']
for name in RUN_MODELS:
    print('=====', name)
    be = T.HFBackend(MODELS[name])
    print('mémoire GPU après chargement : %.1f GB' % (torch.cuda.memory_allocated() / 1e9))
    for lang in LANGS:
        for cond in CONDITIONS:
            cfg = T.Config(conditions=[cond], batch_size=1)
            T.run_all(be, name, items2, OUT2, langs=[lang], aliases={}, cfg=cfg)
            _put_retry('resultats_extension2.jsonl')
            T.run_all(be, name, items1, OUT1, langs=[lang], aliases={}, cfg=cfg)
            _put_retry('resultats_extension.jsonl')
    del be; gc.collect(); torch.cuda.empty_cache()
print('TERMINÉ')
