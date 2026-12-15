"""Recompute every published score from saved predictions and the original CSVs."""
import argparse, hashlib, json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def ndcg(ids,truth):
    ideal=sum(1/np.log2(r+2) for r in range(min(10,len(truth))))
    return sum((s in truth)/np.log2(r+2) for r,s in enumerate(ids[:10]))/ideal if ideal else 0.

def run(data):
    out=ROOT/'analysis/results';out.mkdir(parents=True,exist_ok=True)
    t=pd.read_csv(data/'transactions.csv');a=pd.read_csv(data/'asset_information.csv')
    prices=pd.read_csv(data/'close_prices.csv')
    t=t[(t.transactionType=='Buy')&(t.transactionID>=0)]
    records=[]; details=[]; contexts={};summary={}
    for folder in sorted((ROOT/'runs').iterdir()):
        manifest=json.loads((folder/'run_manifest.json').read_text())
        for name,digest in manifest['data_sha256'].items():
            assert hashlib.sha256((data/name).read_bytes()).hexdigest()==digest,(folder.name,name,'source mismatch')
        cutoff,end=manifest['cutoff'],manifest['end_exclusive'];users=manifest['users']
        eligible=set(a.loc[a.timestamp<cutoff,'ISIN']) & set(prices.loc[(prices.timestamp<cutoff)&(prices.closePrice>0),'ISIN'])
        hist=t[(t.timestamp<cutoff)&t.ISIN.isin(eligible)]
        future=t[(t.timestamp>=cutoff)&(t.timestamp<end)&t.ISIN.isin(eligible)]
        truth=future.groupby('customerID').ISIN.apply(set).to_dict()
        predictions=pd.read_csv(folder/'predictions.csv')
        saved=pd.read_json(folder/'per_user.json').set_index(['user_id','method'])
        expected=json.loads((folder/'metrics.json').read_text())
        responses={r['user_id']:r for r in map(json.loads,(folder/'final_responses.jsonl').read_text().splitlines())}
        pop=hist.groupby('ISIN').customerID.nunique().to_dict()
        history={u:g for u,g in hist.groupby('customerID')}
        for (method,u),g in predictions.groupby(['method','user_id']):
            ids=g.sort_values('rank').ISIN.tolist()
            assert len(ids)==10 and len(set(ids))==10 and set(ids)<=eligible
            assert set(g['rank'])==set(range(1,11)) and u in users
            score=ndcg(ids,truth.get(u,set()))
            assert np.isclose(score,saved.loc[(u,method),'ndcg_at_10'],rtol=0,atol=1e-12)
            assert len(truth.get(u,set()))==saved.loc[(u,method),'relevant_count']
            records.append({'run':folder.name,'method':method,'user_id':u,'ndcg':score})
        frame=pd.DataFrame([r for r in records if r['run']==folder.name])
        for method,g in frame.groupby('method'):
            assert len(g)==len(users)
            assert np.isclose(g.ndcg.mean(),expected[method]['ndcg_at_10'],rtol=0,atol=1e-12)
        wide=frame.pivot(index='user_id',columns='method',values='ndcg')
        for u in users:
            h=history[u];last=h.groupby('ISIN').timestamp.max().to_dict()
            ordered=sorted(last,key=lambda s:(-pd.Timestamp(last[s]).toordinal(),s))
            pool=ordered[:manifest['candidate_count']]
            for s in sorted(eligible,key=lambda s:(-pop.get(s,0),s)):
                if len(pool)>=manifest['candidate_count']:break
                if s not in pool:pool.append(s)
            control=predictions[(predictions.user_id==u)&(predictions.method=='candidate_order_first10')].sort_values('rank').ISIN.tolist()
            assert control==pool[:10],(folder.name,u,control,pool[:10])
            ids=predictions[(predictions.user_id==u)&(predictions.method=='llmrank')].sort_values('rank').ISIN.tolist()
            assert set(ids)<=set(pool)
            fallback=responses[u]['fallback']
            if fallback:assert ids==control
            else:
                raw=responses[u]['raw_response']
                assert ids==json.loads(raw[raw.index('['):raw.rindex(']')+1])
            details.append({'run':folder.name,'user_id':u,'history_assets':len(last),'history_buys':len(h),
                'relevant_assets':len(truth[u]),'fallback':fallback,'control':wide.loc[u,'latest_buy'],
                'llm':wide.loc[u,'llmrank'],'delta':wide.loc[u,'llmrank']-wide.loc[u,'latest_buy'],
                'candidate_recall':len(set(pool)&truth[u])/len(truth[u]),
                'past_bought_picks':len(set(ids)&set(last)),'same_set':set(ids)==set(control)})
            if folder.name=='official_latest50' and not fallback:
                contexts[u]={'history':ordered,'control':control,'llm':ids,'truth':sorted(truth[u]),'pool':pool}
        summary[folder.name]={'users':len(users),'eligible_assets':len(eligible),
            'errors':dict(Counter(r['error'] for r in responses.values() if r['fallback'])),
            'mean_ndcg':frame.groupby('method').ndcg.mean().to_dict()}
        positions=[];times=[];signatures=[]
        for line in (folder/'generations.jsonl').read_text(encoding='utf8').splitlines():
            item=json.loads(line); prompt=item['prompt']; payload=json.loads(prompt[prompt.index('{'):])
            cand=[x['ISIN'] for x in payload['candidate_assets']]
            canonical={**payload,'candidate_assets':sorted(payload['candidate_assets'],key=lambda x:x['ISIN'])}
            signatures.append(hashlib.sha256(json.dumps(canonical,sort_keys=True).encode()).hexdigest())
            raw=item['response']['text']
            if not item.get('cache_hit'): times.append(item['response']['seconds'])
            try:
                ids=json.loads(raw[raw.index('['):raw.rindex(']')+1])
                if len(ids)!=10 or len(set(ids))!=10 or not set(ids)<=set(cand):continue
                positions.extend(cand.index(s)+1 for s in ids)
            except (ValueError,TypeError):pass
        summary[folder.name]['first10_pick_share']=sum(x<=10 for x in positions)/len(positions)
        summary[folder.name]['median_pick_position']=float(np.median(positions))
        summary[folder.name]['mean_generation_seconds']=float(np.mean(times))
        summary[folder.name]['generation_total_seconds']=float(np.sum(times))
        summary[folder.name]['candidate_recall']=float(np.mean([r['candidate_recall'] for r in details if r['run']==folder.name]))
        summary[folder.name]['context_signatures']=sorted(signatures)
    pd.DataFrame(records).to_csv(out/'recomputed_scores.csv',index=False)
    d=pd.DataFrame(details);d.to_csv(out/'user_analysis.csv',index=False)
    valid=d[(d.run=='official_latest50')&~d.fallback].copy()
    valid['history_band']=pd.cut(valid.history_assets,[0,5,20,np.inf],labels=['1-5','6-20','21+'])
    valid['truth_band']=pd.cut(valid.relevant_assets,[0,3,5,np.inf],labels=['3','4-5','6+'])
    groups=[]
    for field in ['history_band','truth_band']:
        for name,g in valid.groupby(field,observed=True):
            groups.append({'grouping':field,'group':str(name),'n':len(g),'control':g.control.mean(),'llm':g.llm.mean(),
                'mean_delta':g.delta.mean(),'better':int((g.delta>1e-12).sum()),'worse':int((g.delta< -1e-12).sum()),'ties':int((g.delta.abs()<=1e-12).sum())})
    pd.DataFrame(groups).to_csv(out/'subgroups.csv',index=False)
    examples=[]
    selected=list(valid.sort_values(['delta','user_id']).head(1).user_id)+list(valid.sort_values(['delta','user_id'],ascending=[False,True]).head(2).user_id)
    for u in selected:
        g=valid[valid.user_id==u].iloc[0]
        examples.append({'user':u,**contexts[u],'delta':float(g.delta),'control_ndcg':float(g.control),'llm_ndcg':float(g.llm)})
    (out/'examples.json').write_text(json.dumps(examples,indent=2))
    # Compare shuffle on the SAME users with valid outputs in both runs.
    normal=d[d.run=='official_latest50'].set_index('user_id')
    shuffled=d[d.run=='official_latest50_shuffle42'].set_index('user_id')
    both=normal.index[~normal.fallback & ~shuffled.fallback]
    summary['paired_shuffle']={'valid_in_both':len(both),'original_mean':normal.loc[both,'llm'].mean(),
        'shuffled_mean':shuffled.loc[both,'llm'].mean(),'mean_difference':(shuffled.loc[both,'llm']-normal.loc[both,'llm']).mean()}
    assert summary['official_latest50']['context_signatures']==summary['official_latest50_shuffle42']['context_signatures']
    for name in summary:
        summary[name].pop('context_signatures',None)
    summary['verification']='All saved per-user scores, means, source hashes, candidate pools, response outputs and fallback lists matched.'
    (out/'verification.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data-dir',type=Path,required=True);args=parser.parse_args();run(args.data_dir)
