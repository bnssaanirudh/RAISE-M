"""Reproduce AirGuard coverage, matched-panel contrasts, and primary trace audit."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
D=Path(__file__).resolve().parent
S=D.parent/'source'
p=pd.read_csv(D/'planned_shards.csv')
c=pd.read_csv(D/'execution_coverage.csv')
m=pd.read_csv(D/'resume_shard_metrics.csv')
s=pd.read_csv(D/'resume_panel_summary.csv')
assert len(p)==len(c)==1368 and p.id.is_unique and c.id.is_unique and set(p.id)==set(c.id) and c.status.eq('COMPLETE').all()
assert len(m)==23256 and not m.duplicated(['id','method']).any() and m.groupby('id').method.nunique().eq(17).all() and set(m.id)==set(p.id)
assert len(s)==714 and s.panel_complete.all() and s.n_stations.eq(12).all()
m['protocol']=np.where(m.fold=='temporal','temporal','geographic')
k=['protocol','horizon','scenario','method']
a=m.groupby(k+['station'],as_index=False)[['n_scored','mae_sum','delta_sum','regret_sum','harm_sum']].sum()
a['mae']=a.mae_sum/a.n_scored
r=a.groupby(k).mae.mean().reset_index(name='recomputed_mae').merge(s,on=k,validate='one_to_one')
assert np.allclose(r.recomputed_mae,r.macro_station_mae,atol=1e-9)
w=s.pivot(index=k[:3],columns='method',values='macro_station_mae')
out=w[['static','tmr','tmr_margin','fixed_median_hgb','fixed_native_hgb','fixed_robust_hgb','fixed_mask_mlp']].copy()
for method in ['tmr','tmr_margin']:
 out[method+'_delta']=w[method]-w.static
 out[method+'_relative_gain_pct']=100*(w.static-w[method])/w.static
fixed=[x for x in w if x.startswith('fixed_')]
out['best_fixed']=w[fixed].idxmin(axis=1)
out['best_fixed_mae']=w[fixed].min(axis=1)
out['tmr_minus_best_fixed']=w.tmr-out.best_fixed_mae
out.to_csv(D/'matched_panels.csv')
print('wins',out.groupby('horizon')[['tmr_delta','tmr_margin_delta']].agg(lambda z:(z<-1e-9).sum()).to_string())
print('primary',out.loc[('temporal',1,'natural')].to_string())
print(out.loc[[('geographic',1,'mcar40'),('temporal',1,'mcar40'),('temporal',6,'mcar40'),('temporal',24,'mcar40')]].to_string())
print('best fixed wins against TMR',int((out.tmr_minus_best_fixed>1e-9).sum()))
# Primary traces: verify hashes and reconstruct matched daily MAE directly from hourly data.
methods={'static':'prediction_static','tmr':'prediction_tmr','tmr_margin':'prediction_tmr_margin','fixed_median_hgb':'candidate_median_hgb','fixed_native_hgb':'candidate_native_hgb','fixed_robust_hgb':'candidate_robust_hgb','fixed_mask_mlp':'candidate_mask_mlp'}
daily=[]
receipt_n=0
max_err=0.
for folder in sorted((D/'primary_raw').iterdir()):
 if not folder.is_dir():continue
 rec=json.loads((folder/'done.json').read_text())
 assert rec['id']==folder.name
 assert set(rec['sha256'])=={'decisions.csv.gz','hourly_predictions.csv.gz','replay_scores.csv.gz','outages.csv'}
 for f,h in rec['sha256'].items():
  assert hashlib.sha256((folder/f).read_bytes()).hexdigest()==h,(folder,f)
  receipt_n+=1
 d=pd.read_csv(folder/'hourly_predictions.csv.gz')
 b=pd.read_csv(folder/'decisions.csv.gz')
 station=folder.name.split('__')[-2]
 for method,col in methods.items():
  zz=d.assign(ae=(d.y-d[col]).abs()).groupby('block_start').agg(n=('y','count'),mae=('ae','mean')).reset_index()
  zz=zz[zz.n>=12]
  bz=b[(b.method==method)&b.mae.notna()][['block_start','mae']]
  z=zz.merge(bz,on='block_start',suffixes=('_raw','_reported'),validate='one_to_one')
  assert len(z)==len(zz)==len(bz),(station,method,len(z),len(zz),len(bz))
  max_err=max(max_err,float((z.mae_raw-z.mae_reported).abs().max()))
  assert np.allclose(z.mae_raw,z.mae_reported,atol=5e-5,rtol=1e-6),(station,method)
  daily.append(z[['block_start','mae_raw']].assign(station=station,method=method))
d=pd.concat(daily,ignore_index=True)
assert d.station.nunique()==12 and receipt_n==48
d.to_csv(D/'primary_daily_recomputed.csv',index=False)
x=d.pivot(index=['block_start','station'],columns='method',values='mae_raw').reset_index()
rows=[]
rng=np.random.default_rng(20261226)
for method in methods:
 if method=='static':continue
 v=x.assign(delta=x[method]-x.static).pivot(index='block_start',columns='station',values='delta').sort_index().to_numpy()
 assert v.shape[1]==12
 station_delta=np.nanmean(v,axis=0)
 rec={'method':method,'delta':float(station_delta.mean()),'stations_improved':int((station_delta<-1e-8).sum()),'stations_equal':int((abs(station_delta)<=1e-8).sum()),'stations_worse':int((station_delta>1e-8).sum()),'n_days':len(v)}
 # clustered station-only sensitivity and common-date circular moving blocks
 def interval(a):return [float(z) for z in np.quantile(a,[.025,.975])]
 rec['station_bootstrap_95']=interval(station_delta[rng.integers(0,12,(10000,12))].mean(axis=1))
 for L in [7,14,28]:
  n=len(v); vals=[]
  for start in range(0,10000,250):
   inds=(rng.integers(0,n,(250,int(np.ceil(n/L)),1))+np.arange(L))%n
   sampled=v[inds.reshape(250,-1)[:,:n]]
   vals.extend(np.nanmean(np.nanmean(sampled,axis=1),axis=1))
  rec[f'common_date_block_{L}d_95']=interval(vals)
 rows.append(rec)
audit={'planned_shards':len(p),'verified_complete_ledger':len(c),'unique_shard_method_rows':len(m),'complete_panel_method_rows':len(s),'independently_checked_primary_file_hashes':receipt_n,'primary_trace_max_daily_mae_difference':max_err,'primary_bootstrap_replicates':10000,'bootstrap_seed':20261226,'primary':rows,'wins_tmr':int((out.tmr_delta<-1e-9).sum()),'wins_margin':int((out.tmr_margin_delta<-1e-9).sum()),'tmr_beaten_by_hindsight_best_fixed':int((out.tmr_minus_best_fixed>1e-9).sum())}
(D/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps(audit,indent=2))
# Matched panels, positive values indicate improvements.
scenarios=['natural','single24','joint72','extended168','blackout24','mcar20','mcar40']
order=[(p,h) for p in ['temporal','geographic'] for h in [1,6,24]]
fig,ax=plt.subplots(2,1,figsize=(8,6.2),layout='constrained')
vals=[np.array([[out.loc[(p,h,sc),f'{meth}_relative_gain_pct'] for sc in scenarios] for p,h in order]) for meth in ['tmr','tmr_margin']]
lim=max(abs(z).max() for z in vals)
for a,z,title in zip(ax,vals,['(a) Unconditional target-mask replay','(b) Replay with fixed 1 µg/m³ switching margin']):
 im=a.imshow(z,cmap='PuOr',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto')
 a.set_title(title,loc='left',fontsize=11,fontweight='bold')
 a.set_xticks(range(7),['Natural','Single\n24 h','Joint\n72 h','Extended\n168 h','Blackout\n24 h','MCAR\n20%','MCAR\n40%'],fontsize=9)
 a.set_yticks(range(6),[f'{p.title()} · {h} h' for p,h in order],fontsize=9)
 a.axhline(2.5,color='white',lw=2)
 for i in range(6):
  for j in range(7):
   a.text(j,i,f'{z[i,j]:+.1f}',ha='center',va='center',fontsize=8.5,color='white' if abs(z[i,j])>lim*.59 else '#202020')
 for sp in a.spines.values():sp.set_visible(False)
fig.colorbar(im,ax=ax,shrink=.86,label='MAE improvement versus static (%)')
fig.savefig(S/'fig15_airguard_horizon.pdf',bbox_inches='tight')
fig.savefig(D/'airguard_horizon.png',dpi=200,bbox_inches='tight')
