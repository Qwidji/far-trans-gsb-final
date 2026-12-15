"""Additional diagnostics requested in the external review; no new inference."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from reproduce import ROOT,ndcg

def run(data):
    t=pd.read_csv(data/'transactions.csv');a=pd.read_csv(data/'asset_information.csv');p=pd.read_csv(data/'close_prices.csv')
    eligible=set(a.loc[a.timestamp<'2021-09-01','ISIN'])&set(p.loc[(p.timestamp<'2021-09-01')&(p.closePrice>0),'ISIN'])
    buys=t[(t.transactionID>=0)&(t.transactionType=='Buy')&t.ISIN.isin(eligible)]
    hist=buys[buys.timestamp<'2021-09-01'];future=buys[(buys.timestamp>='2021-09-01')&(buys.timestamp<'2021-10-31')]
    truths=future.groupby('customerID').ISIN.apply(set).to_dict();history=hist.groupby('customerID').ISIN.apply(set).to_dict()
    pop=hist.groupby('ISIN').customerID.nunique().to_dict();last={u:g.groupby('ISIN').timestamp.max().to_dict() for u,g in hist.groupby('customerID')}
    systems={}
    for name in ['official_latest50','official_latest50_shuffle42']:
        pred=pd.read_csv(ROOT/'runs'/name/'predictions.csv')
        systems[name]={(u,m):g.sort_values('rank').ISIN.tolist() for (u,m),g in pred.groupby(['user_id','method'])}
    original=systems['official_latest50'];shuffled=systems['official_latest50_shuffle42']
    details=pd.read_csv(ROOT/'analysis/results/user_analysis.csv');normal=details[details.run=='official_latest50'].set_index('user_id');shuffle=details[details.run=='official_latest50_shuffle42'].set_index('user_id')
    rows=[];decomp=[];agreements=[]
    for u in normal.index:
        pool=sorted(last[u],key=lambda s:(-pd.Timestamp(last[u][s]).toordinal(),s))[:50]
        for s in sorted(eligible,key=lambda s:(-pop.get(s,0),s)):
            if len(pool)>=50:break
            if s not in pool:pool.append(s)
        truth=truths[u];oracle=ndcg([s for s in pool if s in truth]+[s for s in pool if s not in truth],truth)
        control=original[u,'latest_buy'];llm=original[u,'llmrank'];other=shuffled[u,'llmrank']
        assert oracle+1e-12>=max(ndcg(control,truth),ndcg(llm,truth))
        rows.append({'user_id':u,'oracle_ndcg':oracle,'control_gap':oracle-ndcg(control,truth),'llm_gap':oracle-ndcg(llm,truth)})
        denominator=sum(1/np.log2(i+2) for i in range(min(10,len(truth))))
        for method,ids in [('control',control),('llm',llm)]:
            for kind,target in [('repeat',truth&history[u]),('new',truth-history[u])]:
                score=sum((s in target)/np.log2(i+2) for i,s in enumerate(ids))/denominator
                decomp.append({'user_id':u,'method':method,'kind':kind,'ndcg_component':score,
                               'hits':sum(s in target for s in ids)})
        group=('fallback' if normal.loc[u,'fallback'] else 'valid')+'_to_'+('fallback' if shuffle.loc[u,'fallback'] else 'valid')
        common=set(llm)&set(other);pairs=[(x,y) for i,x in enumerate(sorted(common)) for y in sorted(common)[i+1:]]
        agreement=np.mean([(llm.index(x)-llm.index(y))*(other.index(x)-other.index(y))>0 for x,y in pairs]) if pairs else np.nan
        agreements.append({'user_id':u,'group':group,'shuffle_delta':shuffle.loc[u,'llm']-normal.loc[u,'llm'],
            'overlap10':len(common)/10,'jaccard':len(common)/len(set(llm)|set(other)),
            'shared_pair_agreement':agreement,'common_items':len(common)})
    out=ROOT/'analysis/results';r=pd.DataFrame(rows);r.to_csv(out/'oracle_per_user.csv',index=False)
    ag=pd.DataFrame(agreements);ag.to_csv(out/'shuffle_agreement_per_user.csv',index=False)
    g=ag.groupby('group').agg(n=('user_id','size'),mean_delta=('shuffle_delta','mean'),overlap10=('overlap10','mean'),shared_pair_agreement=('shared_pair_agreement','mean'))
    g['weighted_delta']=g.n/len(normal)*g.mean_delta;g.to_csv(out/'shuffle_decomposition.csv')
    assert np.isclose(g.weighted_delta.sum(),shuffle.llm.mean()-normal.llm.mean())
    parts=pd.DataFrame(decomp);parts.to_csv(out/'repeat_new_components.csv',index=False)
    components=parts.groupby(['method','kind'])[['ndcg_component','hits']].mean().reset_index()
    components.to_csv(out/'repeat_new_summary.csv',index=False)
    for method,expected in [('control',normal.control.mean()),('llm',normal.llm.mean())]:
        assert np.isclose(components.loc[components.method==method,'ndcg_component'].sum(),expected)
    delta=normal.llm-normal.control;rng=np.random.default_rng(42)
    boot=np.mean(rng.choice(delta.to_numpy(),size=(10000,len(delta)),replace=True),axis=1)
    result={'oracle_ndcg':r.oracle_ndcg.mean(),'control_gap':r.control_gap.mean(),'llm_gap':r.llm_gap.mean(),
        'all_user_overlap10':ag.overlap10.mean(),'both_valid_overlap10':ag.loc[ag.group=='valid_to_valid','overlap10'].mean(),
        'all_user_shared_pair_agreement':ag.shared_pair_agreement.mean(),
        'both_valid_shared_pair_agreement':ag.loc[ag.group=='valid_to_valid','shared_pair_agreement'].mean(),
        'paired_bootstrap_95':np.quantile(boot,[.025,.975]).tolist(),
        'valid_mean_delta':normal.loc[~normal.fallback,'delta'].mean(),
        'valid_weight':float((~normal.fallback).mean())}
    assert np.isclose(result['valid_mean_delta']*result['valid_weight'],delta.mean())
    (out/'review_diagnostics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print(g.to_string());print(components.to_string(index=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data-dir',type=Path,required=True);run(ap.parse_args().data_dir)
