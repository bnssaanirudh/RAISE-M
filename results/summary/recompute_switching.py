import pandas as pd
import numpy as np
import sys
from pathlib import Path
x=pd.read_csv(sys.argv[1],low_memory=False)
a=x[x.record_type.eq('risk_detail')].copy()
s=x[(x.record_type.eq('selector')) & x.method.eq('best_static_source')][['trial_id','selected_action','oracle_regret']].rename(columns={'selected_action':'static_action','oracle_regret':'static_regret'})
b=a.merge(s,on='trial_id',validate='many_to_one'); assert len(b)==10000
base=b[b.selected_action.eq(b.static_action)].set_index('trial_id').unconditional_estimated_brier
best=b.sort_values(['unconditional_estimated_brier','selected_action']).drop_duplicates('trial_id').set_index('trial_id')
best['gain']=base-best.unconditional_estimated_brier
assert len(best)==2000
rows=[]
for tau in [0,.001,.0025,.005,.01,.02]:
 switch=(best.gain>tau)&(best.selected_action!=best.static_action)
 regret=np.where(switch,best.oracle_regret,best.static_regret)
 delta=regret-best.static_regret
 rows.append(dict(threshold=tau,switch_rate=switch.mean(),mean_regret=regret.mean(),harm_rate=(delta>1e-12).mean(),improvement_rate=(delta< -1e-12).mean(),mean_delta=delta.mean()))
out=pd.DataFrame(rows);out.to_csv(Path(__file__).with_name('posthoc_switching.csv'),index=False);print(out.to_string(index=False))
