"""Additional editorial revision checks; uses only archived summaries and traces."""
from pathlib import Path
import pandas as pd
import numpy as np
import json,zipfile
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
P=Path(__file__).resolve().parent
D=P.parent/'kais_revision'
# Standalone source bundle contains these two input files.
air=P/'evidence'/'resume_panel_summary.csv'
frozen=P/'evidence'/'historical_frozen.zip'
if not air.exists(): air=D/'latest/airguard/resume_panel_summary.csv'
if not frozen.exists(): frozen=D/'evidence_inputs/historical_frozen.zip'
s=pd.read_csv(air)
assert len(s)==714 and s.panel_complete.all() and s.n_stations.eq(12).all()
w=s.pivot(index=['protocol','horizon','scenario'],columns='method',values='macro_station_mae')
assert len(w)==42
rows=[]
for m in w.columns:
 if m=='tmr_selective': continue
 delta=w[m]-w.static
 rows.append({'method':m,'wins_vs_static':int((delta<-1e-9).sum()),'ties_vs_static':int((abs(delta)<=1e-9).sum()),'losses_vs_static':int((delta>1e-9).sum()),'wins_vs_tmr':int((w[m]-w.tmr<-1e-9).sum()),'wins_vs_static_1h':int((delta[delta.index.get_level_values('horizon')==1]<-1e-9).sum()),'wins_vs_static_6h':int((delta[delta.index.get_level_values('horizon')==6]<-1e-9).sum()),'wins_vs_static_24h':int((delta[delta.index.get_level_values('horizon')==24]<-1e-9).sum()),'gain_ge_1_pct':int((-100*delta/w.static>=1).sum())})
r=pd.DataFrame(rows)
r.to_csv(P/'airguard_fixed_comparator_audit.csv',index=False)
with zipfile.ZipFile(frozen) as z:
 a=pd.read_csv(z.open('all_results_confirmatory.csv'),usecols=['trial_id','dataset','scenario','n_train','n_cal','n_target','target_missing_rate','native_missingness_preserved','covariate_shift'])
 e=a.drop_duplicates('trial_id')
 assert len(e)==2000 and e.groupby(['dataset','scenario']).size().eq(20).all()
 assert e.covariate_shift.all() and not e.native_missingness_preserved.any()
 summary={'classification_environments':len(e),'per_dataset':e.groupby('dataset').size().to_dict(),'ranges':e[['n_train','n_cal','n_target','target_missing_rate']].agg(['min','max']).to_dict(),'airguard_panels':len(w),'airguard_hindsight_best_fixed_beats_tmr':int((w[[x for x in w if x.startswith('fixed_')]].min(axis=1)<w.tmr-1e-9).sum())}
(P/'editorial_audit.json').write_text(json.dumps(summary,indent=2))
# Vector schematic: uncluttered, explicitly separates outcomes.
fig,ax=plt.subplots(figsize=(8.4,3.15));ax.set_xlim(0,8.4);ax.set_ylim(0,3.15);ax.axis('off')
def box(x,y,w,h,title,sub,c='#eaf2f6',edge='#46667b'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.035,rounding_size=.085',fc=c,ec=edge,lw=1.1))
 ax.text(x+w/2,y+h*.68,title,ha='center',va='center',fontsize=9.2,weight='bold',color='#17354a')
 ax.text(x+w/2,y+h*.29,sub,ha='center',va='center',fontsize=8,color='#2c4759')
def arrow(x1,y1,x2,y2):
 ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=11,color='#566c7c',lw=1.1,shrinkA=2,shrinkB=2))
box(.1,2.03,2.08,.75,'Source training','Fit candidate pipelines')
box(.1,.92,2.08,.75,'Labeled reference','Inputs and historical labels')
box(.1,.04,2.08,.63,'Unlabeled target','Observed mask history')
box(2.68,.72,2.2,1.13,'Mask replay','Apply sampled masks\nto reference donors')
box(5.30,.72,1.37,1.13,'Rank risks','Estimated loss\nfor each action')
box(7.07,.72,1.23,1.13,'Select','Switch or\nretain action','#dceee7','#397b65')
arrow(2.18,1.3,2.68,1.3); arrow(2.18,.35,2.68,.94);arrow(4.88,1.28,5.30,1.28);arrow(6.67,1.28,7.07,1.28)
ax.plot([2.18,5.99,5.99],[2.41,2.41,1.85],color='#566c7c',lw=1.1);arrow(5.99,2.05,5.99,1.85)
ax.text(4.3,2.56,'Frozen portfolio',ha='center',fontsize=8.5,color='#4e6271')
ax.text(5.5,.23,'Target outcomes are reserved for retrospective scoring.',ha='center',fontsize=8.6,color='#555')
fig.savefig(P/'workflow.pdf',bbox_inches='tight',pad_inches=.06);plt.close(fig)
print(r.to_string(index=False))
