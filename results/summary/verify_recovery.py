"""Verify recovery shards and table agreement, summarize coverage. No new fitting."""
from pathlib import Path
import json,hashlib
import pandas as pd,numpy as np
out=Path(__file__).parent
def hash_json(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
A=['native_hgb','median_lr','indicator_lr','median_rf','indicator_rf','robust_hgb','robust_rf']
summary={}
for study in ['v4','v5']:
 d=out/f'{study}_recovery';tables=list(d.glob('*_selections.csv'))
 s=pd.concat([pd.read_csv(p) for p in tables],ignore_index=True);a=pd.concat([pd.read_csv(p) for p in d.glob('*_action_risks.csv')],ignore_index=True)
 assert not s.duplicated(['env_id','method']).any() and not a.duplicated(['env_id','method','action']).any()
 oo=a[a.method.eq('static_source')].pivot(index='env_id',columns='action',values='oracle_risk');assert not oo.isna().any().any()
 actual=s.merge(oo.stack().rename('check_risk').reset_index().rename(columns={'action':'selected_action'}),on=['env_id','selected_action'],validate='many_to_one')
 assert np.allclose(actual.check_risk,actual.oracle_risk) and np.allclose(actual.regret,actual.check_risk-actual.best_risk)
 assert len(actual)==len(s)
 n=0;rows=[];ids=set()
 for p in d.glob('*.json'):
    x=json.loads(p.read_text())
    if 'records' not in x:continue
    assert hash_json(x['records'])==x['sha256'],str(p)
    for r in x['records']:
      assert hash_json(r['choices'])==r['decision_sha256'] and r['env_id'] not in ids
      ids.add(r['env_id']);n+=1
      assert len(r['oracle'])==7 and np.isfinite(r['oracle']).all()
      for method,j in r['choices'].items():
        rows.append((r['env_id'],method,A[j],r['oracle'][j]-min(r['oracle'])))
 assert ids==set(s.env_id)
 checks=pd.DataFrame(rows,columns=['env_id','method','action_check','regret_check'])
 w=s.merge(checks,on=['env_id','method'],validate='one_to_one')
 assert len(w)==len(s) and (w.selected_action==w.action_check).all() and np.allclose(w.regret,w.regret_check,atol=1e-12)
 cov=s.groupby(['phase','dataset']).env_id.nunique().reset_index(name='environments')
 cov.to_csv(out/f'{study}_recovery_coverage.csv',index=False)
 summary[study]={'environment_count':n,'datasets':s.dataset.nunique(),'selector_rows':len(s),'action_risk_rows':len(a),'verified_decision_hashes':n,'phase_counts':s.groupby('phase').env_id.nunique().to_dict()}
 # Explicit within-task equal dataset means; no pooling losses between binary, regression, multiclass.
 main=s[(s.phase!='v5_stress')&(s.mechanism!='MNAR')]
 panel=main.groupby(['task','dataset','method']).regret.mean().reset_index()
 panel.to_csv(out/f'{study}_recovery_full_method_dataset.csv',index=False)
 panel.groupby(['task','method']).regret.mean().reset_index().to_csv(out/f'{study}_recovery_task_macro.csv',index=False)
 if study=='v5':
    w=panel[panel.task.eq('bin')].pivot(index='dataset',columns='method',values='regret')
    rows=[]
    for x,y in [('tmr_unconditional','static_source'),('v5_paired_gate','tmr_unconditional'),('v5_paired_gate','static_source')]:
      z=(w[x]-w[y]).to_numpy();r=np.random.default_rng(20261222);boot=r.choice(z,size=(20000,len(z)),replace=True).mean(1)
      lo,hi=np.quantile(boot,[.025,.975]);rows.append(dict(method=x,comparator=y,clusters=len(z),mean_delta=z.mean(),ci_lower=lo,ci_upper=hi))
    pd.DataFrame(rows).to_csv(out/'v5_recovery_binary_paired.csv',index=False)
json.dump(summary,open(out/'recovery_verification.json','w'),indent=2);print(json.dumps(summary,indent=2))
