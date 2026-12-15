import json, csv, random, statistics as st, importlib.util, sys
from datetime import date
"""Paired bootstrap CIs, common-valid cohort, pool recall/oracle and a same-pool frequency-recency check.
Usage: python3 review_analysis.py PACKAGE_DIR FAR_TRANS_DIR RUNS_DIR DEV_USERS_FILE"""
P, D, R, DEV = sys.argv[1], sys.argv[2], sys.argv[3].rstrip('/') + '/', sys.argv[4]
from pathlib import Path
spec=importlib.util.spec_from_file_location('st',P+'/far_trans_starter/starter.py'); S=importlib.util.module_from_spec(spec); spec.loader.exec_module(S)

def per(run):
    s={}
    for r in json.load(open(R+run+'/per_user.json')): s.setdefault(r['user_id'],{})[r['method']]=r['ndcg_at_10']
    fr={json.loads(l)['user_id']:json.loads(l) for l in open(R+run+'/final_responses.jsonl')}
    return s,fr
A,fa=per('official_latest50'); B,fb=per('official_latest50_shuffle42')
users=list(A)
def boot(d,n=10000,seed=0):
    rng=random.Random(seed); m=len(d); xs=sorted(st.mean(rng.choices(d,k=m)) for _ in range(n))
    return round(st.mean(d),4),round(xs[int(.025*n)],4),round(xs[int(.975*n)],4)
print('main llm-ctrl all users', boot([A[u]['llmrank']-A[u]['candidate_order_first10'] for u in users]))
print('shuffle-llm all users', boot([B[u]['llmrank']-A[u]['llmrank'] for u in users]))
import collections
def errs(fr):
    c=collections.Counter()
    for r in fr.values():
        if r['fallback']: c[r['error'].split(';')[0][:40]]+=1
    return c
print('shuffle fallbacks', sum(errs(fb).values()), errs(fb))
va={u for u in users if not fa[u]['fallback']}; vb={u for u in users if not fb[u]['fallback']}
both=sorted(va&vb); print('valid A',len(va),'valid B',len(vb),'both',len(both))
print(' common: llm-ctrl',boot([A[u]['llmrank']-A[u]['candidate_order_first10'] for u in both]),
      ' shuf-ctrl',boot([B[u]['llmrank']-A[u]['candidate_order_first10'] for u in both]),
      ' shuf-llm',boot([B[u]['llmrank']-A[u]['llmrank'] for u in both]))
# oracle + recall + RF baseline on official and dev
def pools(cutoff,usersfile):
    assets,profiles,history,truth,end,_=S.load_data(Path(D),cutoff,60)
    us=[l.strip() for l in open(usersfile) if l.strip()]
    ev=S.scan_recent_events(Path(D),cutoff,assets)
    pop=S.popularity_scores(history,assets); poporder=S.order(pop)
    out={}
    for u in us:
        last={}; 
        for ts,i,k in ev.get(u,()):
            if k=='Buy' and ts>last.get(i,''): last[i]=ts
        pre=sorted(last,key=lambda i:(-date.fromisoformat(last[i]).toordinal(),i))
        pool=pre[:50]; seen=set(pool)
        for i in poporder:
            if len(pool)>=50: break
            if i not in seen: pool.append(i); seen.add(i)
        cnt=history.get(u,{})
        rf=sorted(pool,key=lambda i:(-cnt.get(i,0),-(date.fromisoformat(last[i]).toordinal() if i in last else 0),pool.index(i)))
        out[u]=dict(pool=pool,truth=truth.get(u,set()),rf=rf[:10],lb=pool[:10],npast=len(pre))
    return out
for name,cut,uf in [('dev','2021-06-01',DEV),('official','2021-09-01',P+'/users.txt')]:
    o=pools(cut,uf)
    rec=[len(v['truth']&set(v['pool']))/len(v['truth']) for v in o.values() if v['truth']]
    def ideal(v):
        rel=v['truth']&set(v['pool']); return sorted(rel)[:10]+[i for i in v['pool'] if i not in rel][:max(0,10-len(rel))]
    orc=[S.ndcg10(ideal(v),v['truth']) for v in o.values()]
    lb=[S.ndcg10(v['lb'],v['truth']) for v in o.values()]; rf=[S.ndcg10(v['rf'],v['truth']) for v in o.values()]
    print(name,'users',len(o),'pool recall',round(st.mean(rec),3),'oracle@10 in pool',round(st.mean(orc),4),
          'latest_buy',round(st.mean(lb),4),'RF same pool',round(st.mean(rf),4),'over50 past',sum(v['npast']>50 for v in o.values()))
