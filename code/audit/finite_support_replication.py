"""Independent CPU replication of V5 finite-support conditional transport.
The data-generating law is known by design; no claim about real deployment.
"""
from itertools import product
import numpy as np
import pandas as pd
from pathlib import Path
import sys
out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
S=np.array(list(product([0,1], repeat=3)));h,y,m=S.T
L=np.column_stack([m*y,m*(1-y),np.full(8,.23)])
def law(a,gap):
    pH=np.where(h,a,1-a); pY1=.15+.70*h; pY=np.where(y,pY1,1-pY1);pM1=.5+gap*(h-.5);pM=np.where(m,pM1,1-pM1)
    return pH*pY*pM
def q(r,t,conditional):
    if not conditional: return np.array([r[(h==H)&(y==Y)].sum()*t[m==M].sum() for H,Y,M in S])
    return np.array([t[(h==H)&(m==M)].sum()*r[(h==H)&(y==Y)].sum()/r[h==H].sum() for H,Y,M in S])
rng=np.random.default_rng(20261222)
rows=[]
for a,tilt,gap in product([.1,.5,.9],[0.,.2,.4],[0.,.3,.6]):
    r=law(a,0); t=law(float(np.clip(a+tilt,.05,.95)),gap); truth=t@L
    for rep in range(100):
        # Sample only the target observed H,M marginal; do not generate a target Y for replay.
        rhat=(rng.multinomial(400,r)+.5)/404
        hm=np.array(list(product([0,1],repeat=2))); pm=np.array([t[(h==H)&(m==M)].sum() for H,M in hm]); counts=rng.multinomial(400,pm)
        # Equivalent half-count each latent state => +1 for each observed H,M cell.
        t_obs=(counts+1)/404
        that=np.array([t_obs[np.where((hm[:,0]==H)&(hm[:,1]==M))[0][0]]/2 for H,Y,M in S])
        for label,cond in [('conditional',True),('unconditional',False)]:
            pop=q(r,t,cond); estimate=pop@L; err=np.abs(estimate-truth).max(); tv=.5*np.abs(pop-t).sum(); regret=truth[estimate.argmin()]-truth.min()
            assert np.isclose(pop.sum(),1) and err<=tv+1e-12 and regret<=2*err+1e-12
            if cond: assert np.allclose(pop,t,atol=1e-12)
            finite=q(rhat,that,cond)@L
            rows.append(dict(ref_anchor=a,tilt=tilt,mask_gap=gap,rep=rep,method=label,population_error=err,population_regret=regret,finite_error=np.abs(finite-truth).max(),finite_regret=truth[finite.argmin()]-truth.min()))
d=pd.DataFrame(rows);assert len(d)==5400
d.to_csv(out/'finite_support_replication_rows.csv',index=False)
summary=d.groupby('method')[['population_error','population_regret','finite_error','finite_regret']].mean();summary.to_csv(out/'finite_support_replication_summary.csv'); print(summary.to_string())
# Non-identification: for two observationally indistinguishable worlds, choosing action 1 with probability p has risk regret .8*(1-p) and .8*p.
p=np.linspace(0,1,1001); assert np.isclose(np.maximum(.8*p,.8*(1-p)).min(),.4)
