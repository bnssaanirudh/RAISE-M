"""Read-only reaggregation of archived summary evidence, not independent refitting."""
from pathlib import Path
import json, zipfile
import pandas as pd
import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
P=Path(__file__).resolve().parent/'evidence'
with zipfile.ZipFile(P/'historical_frozen.zip') as z:
    a=pd.read_csv(z.open('all_results_confirmatory.csv'))
    b=pd.read_csv(z.open('fingerprint_knn_results.csv'))
a=pd.concat([a[~a.method.str.startswith('risk_bound') & a.method.ne('risk_detail')],b],ignore_index=True)
w=a.pivot(index=['dataset','scenario','trial_id'],columns='method',values='oracle_regret')
assert w.shape==(2000,13) and not w.isna().any().any()
d=w.unconditional_replay-w.best_static_source
base=w.best_static_source.mean(); tmr=w.unconditional_replay.mean()
assert round(base,6)==.004167 and round(tmr,6)==.002230
assert ((d>1e-12).sum(),(d<-1e-12).sum(),(abs(d)<=1e-12).sum())==(181,373,1446)
q=w.groupby(level=[0,1]).mean()
f=friedmanchisquare(*q.T.to_numpy())
p=sorted([(m,float(wilcoxon(q.unconditional_replay,q[m]).pvalue)) for m in q if m!='unconditional_replay'],key=lambda x:x[1])
adj=np.minimum(1,np.maximum.accumulate([val*(len(p)-i) for i,(_,val) in enumerate(p)]))
ps=dict(zip([m for m,_ in p],adj))
assert round(f.statistic,3)==296.631 and f'{ps["best_static_source"]:.2e}'=='2.48e-10'
D=q.best_static_source-q.unconditional_replay; D=D[abs(D)>1e-12]; ranks=rankdata(abs(D))
rbc=float((ranks[D>0].sum()-ranks[D<0].sum())/ranks.sum())
assert round(rbc,3)==.824
s=pd.read_csv(P/'resume_panel_summary.csv'); cov=pd.read_csv(P/'execution_coverage.csv'); raw=pd.read_csv(P/'resume_shard_metrics.csv')
assert len(cov)==1368 and cov.status.eq('COMPLETE').all() and cov.id.is_unique
assert len(raw)==23256 and not raw.duplicated(['id','method']).any() and set(raw.id)==set(cov.id)
assert len(s)==714 and s.panel_complete.all() and s.n_stations.eq(12).all()
u=s.pivot(index=['protocol','horizon','scenario'],columns='method',values='macro_station_mae')
assert len(u)==42 and u.shape[1]==17
# Reconcile each of the exported matched panel MAE columns with the panel summary.
m=pd.read_csv(P/'matched_panels.csv').set_index(['protocol','horizon','scenario']).sort_index()
for c in ['static','tmr','tmr_margin','fixed_median_hgb','fixed_native_hgb','fixed_robust_hgb','fixed_mask_mlp']:
    assert np.allclose(u[c].sort_index(),m[c],atol=1e-10,rtol=0)
wins={k:{str(h):int((u.loc[u.index.get_level_values('horizon')==h,k]<u.loc[u.index.get_level_values('horizon')==h,'static']-1e-9).sum()) for h in [1,6,24]} for k in ['tmr','tmr_margin']}
assert wins=={'tmr':{'1':10,'6':9,'24':0},'tmr_margin':{'1':12,'6':10,'24':0}}
gain=(u.static-u.tmr)*100/u.static
assert round(gain.max(),2)==22.24
fixed=[c for c in u if c.startswith('fixed_')]
assert (u[fixed].min(axis=1)<u.tmr-1e-9).sum()==41
z={'scope':'Archived summary records; no independent fit or full raw trace verification', 'classification':{'environments':len(w),'methods':len(w.columns),'mean_static_regret':base,'mean_tmr_regret':tmr,'relative_reduction_percent':100*(base-tmr)/base,'harm':181,'improve':373,'tie':1446,'friedman_statistic':float(f.statistic),'friedman_p':float(f.pvalue),'holm_p_static':float(ps['best_static_source']),'rank_biserial':rbc},'airguard':{'complete_settings':len(cov),'setting_method_records':len(raw),'panel_method_rows':len(s),'panels':len(u),'natural_temporal_1h_static_mae':float(u.loc[('temporal',1,'natural'),'static']),'natural_temporal_1h_tmr_mae':float(u.loc[('temporal',1,'natural'),'tmr']),'max_tmr_gain_pct':float(gain.max()),'wins_vs_static_by_horizon':wins,'hindsight_best_fixed_wins_vs_tmr':41,'matched_panel_mae_columns_reconciled':7}}
print(json.dumps(z,indent=2))
