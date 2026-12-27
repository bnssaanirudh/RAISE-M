"""CPU-only arithmetic and paired sensitivity audit of archived RAISE-M outputs.
No retraining, no network access or claims of authentic run reproduction.
Usage: python recompute.py INPUT_DIR OUTPUT_DIR
INPUT_DIR must contain historical_frozen.zip, Q1_01/02/03 archives,
v4_all_selections.csv, v4_status.json, and v5_theory_simulation.csv.
"""
import sys, json, zipfile, hashlib, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from scipy.stats import rankdata
P,O=map(Path,sys.argv[1:3]); O.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(20261222)
def readzip(f,suffix):
    with zipfile.ZipFile(P/f) as z:
        assert z.testzip() is None
        n=[n for n in z.namelist() if n.endswith(suffix)]
        assert len(n)==1, n
        return pd.read_csv(z.open(n[0]))
def holm(p):
    x=np.array(p); i=np.argsort(x); adj=np.maximum.accumulate(x[i]*(len(x)-np.arange(len(x)))); y=np.empty(len(x));y[i]=np.minimum(adj,1);return y
def pairs(w, a,b,clusters,study,allow_test=True):
    x=w[a]-w[b]; grouped=x.groupby(level=clusters).mean(); g=grouped.to_numpy()
    boot=rng.choice(g,(20000,len(g)),replace=True).mean(axis=1)
    signs=np.array(list(itertools.product([-1,1],repeat=len(g))))
    p=float(np.mean(abs(signs@g/len(g))>=abs(g.mean())-1e-15)) if allow_test else None
    loo=np.array([(g.sum()-v)/(len(g)-1) for v in g])
    row=dict(study=study,comparison=a+' minus '+b,n=len(x),n_clusters=len(g),mean_delta=x.mean(),cluster_mean_delta=g.mean(),cluster_ci_low=np.quantile(boot,.025),cluster_ci_high=np.quantile(boot,.975),signflip_p=p,better_clusters=int((g<-1e-12).sum()),worse_clusters=int((g>1e-12).sum()),ties_clusters=int((abs(g)<=1e-12).sum()),improved_environments=int((x<-1e-12).sum()),harmed_environments=int((x>1e-12).sum()),tied_environments=int((abs(x)<=1e-12).sum()),p95_delta=np.quantile(x,.95),worst_delta=x.max(),loo_min=loo.min(),loo_max=loo.max())
    return row,grouped
# Frozen source rows plus independently archived LODO fingerprint
f=readzip('historical_frozen.zip','all_results_confirmatory.csv')
fp=readzip('historical_frozen.zip','fingerprint_knn_results.csv')
s=f[(f.record_type=='selector') & ~f.method.str.startswith('risk_bound')].copy()
s=pd.concat([s,fp],ignore_index=True)
assert s.trial_id.nunique()==2000 and s.method.nunique()==13 and len(s)==26000
assert not s.duplicated(['trial_id','method']).any()
detail=f[f.record_type=='risk_detail'][['trial_id','selected_action','selected_true_brier']].rename(columns={'selected_true_brier':'action_risk'})
assert len(detail)==10000 and not detail.duplicated(['trial_id','selected_action']).any()
check=s.merge(detail,on=['trial_id','selected_action'],validate='many_to_one')
assert len(check)==len(s)
assert np.allclose(check.selected_true_brier,check.action_risk,rtol=0,atol=1e-10)
oracle=detail.groupby('trial_id').action_risk.min()
assert np.allclose(check.oracle_brier,check.trial_id.map(oracle),rtol=0,atol=1e-10)
assert np.allclose(check.oracle_regret,check.action_risk-check.trial_id.map(oracle),rtol=0,atol=1e-10)
w=s.pivot(index=['dataset','scenario','seed'],columns='method',values='oracle_regret'); assert w.shape==(2000,13) and not w.isna().any().any()
block=w.groupby(level=['dataset','scenario']).mean(); assert len(block)==100
fr=friedmanchisquare(*[block[c] for c in block])
a='unconditional_replay'; b='best_static_source'
ps=[]; rivals=[m for m in block if m!=a]; effects=[]
for m in rivals:
    d=block[a]-block[m]; nz=d[abs(d)>1e-15]; ranks=rankdata(abs(nz)); effects.append(float((ranks[nz<0].sum()-ranks[nz>0].sum())/ranks.sum()));ps.append(float(wilcoxon(d).pvalue))
pd.DataFrame(dict(method=rivals,p_raw=ps,p_holm=holm(ps),rank_biserial_favoring_tmr=effects)).to_csv(O/'frozen_block_inference.csv',index=False)
s.groupby('method').agg(n=('trial_id','size'),mean_regret=('oracle_regret','mean'),oracle_hit=('hit_oracle','mean'),risk_mae=('risk_mae','mean')).sort_values('mean_regret').to_csv(O/'frozen_method_summary.csv')
rows=[]; per=[]
for m in [b,'conditional_replay','stabilized_ipw','dr_mcare_raw']:
    r,g=pairs(w,a,m,'dataset','frozen_2000');rows.append(r);per.append(g.rename(r['comparison']))
pd.concat(per,axis=1).to_csv(O/'frozen_dataset_deltas.csv')
# Q1 independent row-integrity and matched sensitivity
q1=readzip('Q1_01_OPENML_324_PAPER_ACTUAL_RESULTS.zip','selection.csv'); qa=readzip('Q1_01_OPENML_324_PAPER_ACTUAL_RESULTS.zip','action_level.csv')
keys=['dataset','mechanism','rate','seed','method']
assert len(q1)==2268 and len(qa)==15876 and not q1.duplicated(keys).any() and not qa.duplicated(keys+['action']).any()
qc=q1.merge(qa,left_on=keys+['selected_action'],right_on=keys+['action'],validate='one_to_one')
assert len(qc)==2268 and np.allclose(qc.oracle_risk,qc.target_oracle_risk,atol=1e-10,rtol=0)
qbest=qa.groupby(keys).target_oracle_risk.min().rename('best').reset_index()
qc=qc.merge(qbest,on=keys)
assert np.allclose(qc.regret,qc.target_oracle_risk-qc.best,atol=1e-10,rtol=0)
q2=readzip('Q1_02_LODO_324_PAPER_ACTUAL_RESULTS.zip','matched_324_methods.csv')
assert len(q2)==3888 and not q2.duplicated(keys).any()
qcheck=q1.merge(q2,on=keys,suffixes=('_1','_2'),validate='one_to_one');assert len(qcheck)==len(q1) and np.allclose(qcheck.regret_1,qcheck.regret_2,atol=1e-10,rtol=0) and (qcheck.selected_action_1==qcheck.selected_action_2).all()
q=q2.pivot(index=keys[:-1],columns='method',values='regret');assert q.shape==(324,12) and q.notna().all().all()
q2.groupby('method').agg(n=('regret','size'),mean_regret=('regret','mean'),hit=('hit','mean')).sort_values('mean_regret').to_csv(O/'q1_method_summary.csv')
per=[]
for a,b in [('tmr_unconditional','static_source'),('or_tmr_blend','tmr_unconditional'),('or_tmr_blend','static_source')]:
    r,g=pairs(q,a,b,'dataset','q1_324');rows.append(r);per.append(g.rename(r['comparison']))
pd.concat(per,axis=1).to_csv(O/'q1_dataset_deltas.csv')
p=readzip('Q1_03_MATCHED_PREDICTOR_162_RESULTS.zip','matched_external_predictors.csv')
assert len(p)==486 and not p.duplicated(keys).any()
p.groupby('method').brier.agg(['count','mean']).to_csv(O/'q1_predictors.csv')
# V4 partial: retain exact phase separation; no significance claim.
v=pd.read_csv(P/'v4_all_selections.csv');va=pd.read_csv(P/'v4_all_action_risks.csv'); st=json.loads((P/'v4_status.json').read_text())
assert not v.duplicated(['env_id','method']).any()
assert not va.duplicated(['env_id','method','action']).any()
# Some selectors (e.g. adaptive) have no explicit per-action risk table; validate against invariant environment/action oracle risks.
va0=va.groupby(['env_id','action']).oracle_risk.agg(['min','max']).reset_index();assert np.allclose(va0['min'],va0['max'],atol=1e-10,rtol=0)
vc=v.merge(va0,left_on=['env_id','selected_action'],right_on=['env_id','action'],validate='many_to_one')
assert len(vc)==len(v) and np.allclose(vc.oracle_risk,vc['min'],atol=1e-10,rtol=0)
vbest=va0.groupby('env_id')['min'].min()
assert np.allclose(v.regret,v.oracle_risk-v.env_id.map(vbest),atol=1e-10,rtol=0)
counts=v.groupby('phase').env_id.nunique().to_dict(); assert counts==st['observed']
v=v[(v.phase=='confirmation') & (v.mechanism!='MNAR')]
v4=v.pivot(index=['family','dataset','env_id'],columns='method',values='regret');assert len(v4)==960 and v4.notna().all().all()
v4.groupby(level='family').mean().to_csv(O/'v4_partial_family_regret.csv')
v4.mean().rename('environment_mean_regret').to_frame().join(v4.groupby(level='family').mean().mean().rename('equal_family_mean_regret')).sort_values('equal_family_mean_regret').to_csv(O/'v4_partial_method_summary.csv')
for a,b in [('adaptive','tmr_unconditional'),('adaptive','static_source'),('adaptive','or_tmr_blend'),('tmr_unconditional','static_source')]:
    r,g=pairs(v4,a,b,'family','v4_partial_non_mnar',False);rows.append(r)
# V5 controlled toy model only: matched within parameter setting and seed.
toy=pd.read_csv(P/'v5_theory_simulation.csv'); assert len(toy)==5400 and not toy.duplicated(['seed','ref_anchor','tilt','mask_gap','method']).any()
t=toy.groupby('method')[['population_max_error','population_regret','finite_max_error','finite_regret']].agg(['mean','median','max'])
t.to_csv(O/'v5_synthetic_summary.csv')
pd.DataFrame(rows).to_csv(O/'paired_sensitivity.csv',index=False)
summary=dict(frozen={'n':len(w),'n_blocks':len(block),'n_methods':len(w.columns),'friedman_chi2':float(fr.statistic),'friedman_p':float(fr.pvalue),'tmr':float(w.unconditional_replay.mean()),'static':float(w.best_static_source.mean()),'relative_reduction':float(1-w.unconditional_replay.mean()/w.best_static_source.mean())},q1={'environments':len(q),'methods':len(q.columns),'predictor_settings':len(p)//3},v4={'counts':counts,'expected':st['expected'],'scientific_gate':st['scientific_verdict'],'observed_non_mnar':len(v4)},v5={'synthetic_settings':len(toy)//2,'method_rows':len(toy),'public_data_completed':0},audit='Stored-result arithmetic and paired sensitivity only; no retraining; no execution provenance certification.')
(O/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
