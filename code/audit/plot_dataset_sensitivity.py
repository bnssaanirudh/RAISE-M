import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
p,out=map(Path,sys.argv[1:3])
s=pd.read_csv(p/'frozen_dataset_deltas.csv',index_col=0).iloc[:,0].sort_values()
q=pd.read_csv(p/'q1_dataset_deltas.csv',index_col=0).iloc[:,0].sort_values()
fig,axes=plt.subplots(1,2,figsize=(10.2,4.4),layout='constrained',sharex=True)
for ax,x,title in zip(axes,[s,q],['A  Frozen historical matrix (10 datasets)','B  Later public-data study (6 datasets)']):
    colors=['#247567' if v<0 else '#B76643' if v>0 else '#9CA3AF' for v in x]
    ax.barh([a.replace('_',' ').replace('-',' ') for a in x.index],x*1000,color=colors,height=.65)
    ax.axvline(0,color='#333333',lw=.9);ax.invert_yaxis();ax.set_title(title,fontsize=10,loc='left',fontweight='bold');ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True);ax.set_xlabel('TMR − static regret (× $10^{-3}$)',fontsize=10);ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',labelsize=9,length=0)
fig.savefig(out,bbox_inches='tight')
