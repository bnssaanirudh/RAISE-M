"""Reaggregate archived risks and forecast shard metrics; no new fitting."""
import argparse, json, zipfile
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('--evidence', type=Path, default=Path(__file__).resolve().parent/'evidence')
p.add_argument('--output', type=Path, default=Path.cwd())
args=p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(args.evidence/'historical_frozen.zip') as z:
    raw=pd.read_csv(z.open('all_results_confirmatory.csv'))
detail=raw[raw.method.eq('risk_detail')]
assert len(detail)==10000
true=detail.pivot(index='trial_id',columns='selected_action',values='selected_true_brier')
assert true.shape==(2000,5) and np.isfinite(true).all().all()
methods={'unconditional_replay':'unconditional_estimated_brier','conditional_replay':'conditional_replay_estimated_brier','ipw':'ipw_estimated_brier','stabilized_ipw':'stabilized_ipw_estimated_brier','outcome_regression':'or_estimated_brier','dr_mcare_raw':'dr_raw_estimated_brier'}
rows=[]
v=true.to_numpy(); best=v.min(axis=1); idx=np.arange(len(v)); pairs=list(combinations(range(v.shape[1]),2))
for method, column in methods.items():
    est=detail.pivot(index='trial_id',columns='selected_action',values=column).reindex_like(true)
    e=est.to_numpy()-v; D=e.max(axis=1)-e.min(axis=1)
    actual=raw[raw.method.eq(method)].set_index('trial_id').reindex(true.index)
    a=true.columns.get_indexer(actual.selected_action)
    assert (a>=0).all() and np.isfinite(e).all()
    assert np.all(est.to_numpy()[idx,a]<=est.to_numpy().min(axis=1)+1e-10)
    regret=v[idx,a]-best
    assert np.allclose(regret,actual.oracle_regret,rtol=0,atol=1e-10)
    assert np.all(regret<=D+1e-10)
    positive=regret>1e-12
    rows.append(dict(method=method,environments=len(v),absolute_mae=np.abs(e).mean(),mean_max_contrast_error=D.mean(),mean_pairwise_error=np.abs(np.column_stack([e[:,i]-e[:,j] for i,j in pairs])).mean(),mean_regret=regret.mean(),positive_regret_count=positive.sum(),mean_regret_if_positive=regret[positive].mean()))
pd.DataFrame(rows).to_csv(args.output/'decision_contrast_summary.csv',index=False)
base=raw[raw.method.eq('best_static_source')].set_index('trial_id').reindex(true.index)
tmr=raw[raw.method.eq('unconditional_replay')].set_index('trial_id').reindex(true.index)
a=true.columns.get_indexer(base.selected_action); b=true.columns.get_indexer(tmr.selected_action)
u=detail.pivot(index='trial_id',columns='selected_action',values=methods['unconditional_replay']).reindex_like(true).to_numpy()
delta=v[idx,b]-v[idx,a]; gain=u[idx,a]-u[idx,b]
switch={}
for tau in [0,.005]:
    take=(a!=b)&((gain>tau) if tau else True)
    switch[str(tau)]={'switches':int(take.sum()), 'harmful':int((take&(delta>1e-12)).sum()),'beneficial':int((take&(delta<-1e-12)).sum()),'tied':int((take&(abs(delta)<=1e-12)).sum())}
r=pd.read_csv(args.evidence/'resume_shard_metrics.csv')
s=pd.read_csv(args.evidence/'resume_panel_summary.csv')
r['protocol']=np.where(r.fold.eq('temporal'),'temporal','geographic')
keys=['protocol','horizon','scenario','method']; sums=['mae_sum','delta_sum','regret_sum','harm_sum']
g=r.groupby(keys+['station'])[['n_scored']+sums].sum()
assert (g.n_scored>0).all()
g[sums]=g[sums].div(g.n_scored,axis=0)
z=g.groupby(keys)[sums].mean(); s=s.set_index(keys).sort_index()
assert z.index.equals(s.index) and len(z)==714
errors={}
for a,b in zip(sums,['macro_station_mae','macro_station_delta','macro_station_regret','macro_station_harm']):
    errors[b]=float(np.max(np.abs(z[a]-s[b])))
    assert errors[b]<1e-10
u=s.macro_station_mae.unstack('method')
win=[]
for method in u.columns.drop('tmr_selective'):
    d=u[method]-u.static
    win.append(dict(method=method,**{f'win_{h}h':int((d[d.index.get_level_values('horizon')==h]<-1e-9).sum()) for h in [1,6,24]},win=int((d<-1e-9).sum()),tie=int((abs(d)<=1e-9).sum()),loss=int((d>1e-9).sum()),win_vs_tmr=int((u[method]-u.tmr<-1e-9).sum()),win_1pct=int((d<=-.01*u.static).sum())))
pd.DataFrame(win).to_csv(args.output/'forecast_win_counts_recomputed.csv',index=False)
report={'scope':'Archived action risks and shard summaries, not raw prediction replay or refitting','contrast_decisions_checked':12000,'all_regret_bounds_hold':True,'switch_diagnostics':switch,'forecast_panel_method_rows':len(z),'forecast_panel_values_checked':len(z)*4,'forecast_max_abs_discrepancy':errors}
(args.output/'decision_contrast_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
