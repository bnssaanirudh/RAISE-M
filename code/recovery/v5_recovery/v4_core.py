from __future__ import annotations
import os, io, json, hashlib, time, itertools, zipfile, traceback, platform
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import requests

ACTIONS=['native_hgb','median_lr','indicator_lr','median_rf','indicator_rf','robust_hgb','robust_rf']
BASE=['static_source','tmr_unconditional','tmr_conditional','outcome_regression','or_tmr_blend','stabilized_ipw','random_control','fixed_dev_action','fingerprint_knn','meta_ridge']
# One development-only grid. Each entry is (OR weight, conditional weight, margin multiplier, disagreement penalty).
GRID=list(itertools.product([0.,.5],[0.,.5],[0.,1.,2.],[0.,.5]))
FEATURES=['mask_mean','mask_gap','mask_column_l1','mask_row_sd','mask_unique_fraction','domain_auc','ess_ratio','rank_disagreement','replay_gap','n_ref','n_target','n_features']

def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(o): return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def atomic(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_bytes(canonical(obj)); os.replace(tmp,path)
def rng(s): return np.random.default_rng(int(s))
def seeded(*parts): return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:4],'little')
def finite(a):
    a=np.asarray(a,float); assert np.isfinite(a).all(); return a

def fetch_bytes(url, attempts=4):
    last=None
    for i in range(attempts):
        try:
            r=requests.get(url,timeout=(20,150)); r.raise_for_status(); return r.content
        except requests.RequestException as e:
            last=e; time.sleep(min(2**i,8))
    raise RuntimeError(f'Download failed {url}: {last}')

def get_cached(url,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        b=fetch_bytes(url); tmp=path.with_suffix('.tmp'); tmp.write_bytes(b); os.replace(tmp,path)
    return path.read_bytes()

def load_uci(spec,root):
    id,name,task,family=spec; root=Path(root); url=f'https://archive.ics.uci.edu/api/dataset?id={id}'
    rawmeta=get_cached(url,root/f'{id}_metadata.json'); j=json.loads(rawmeta); md=j['data']; assert int(md.get('uci_id',id))==id, 'Wrong dataset metadata'; variables=md.get('variables') or j.get('variables')
    if not variables: raise ValueError('UCI metadata has no variable roles')
    data_url=md.get('data_url'); assert data_url and data_url.startswith('https://'), (id,data_url)
    b=get_cached(data_url,root/f'{id}_data.csv'); d=pd.read_csv(io.BytesIO(b),na_values=['?','NA','N/A'],low_memory=False)
    targets=[v['name'] for v in variables if str(v.get('role','')).lower()=='target']; names=[v['name'] for v in variables if str(v.get('role','')).lower()=='feature' and str(v.get('type','')).lower() in ('integer','continuous','real','numeric','float','binary')]
    # Numeric feature subset only; no ordinal encoding of nominal features. Explicit target for multioutput energy.
    if id==242: targets=targets[:1] # first metadata target (heating load); recorded in manifest
    if len(targets)!=1: raise ValueError(f'Expected single target, got {targets}')
    target=targets[0]; names=[n for n in names if n in d.columns and n!=target]
    if id==222: names=[n for n in names if n.lower()!='duration'] # post-call variable excluded
    if len(names)<2: raise ValueError(f'Insufficient numeric feature columns: {names}')
    y=d[target]; ok=y.notna(); X=d.loc[ok,names].apply(pd.to_numeric,errors='coerce').to_numpy(float); y=y.loc[ok].to_numpy()
    X[~np.isfinite(X)]=np.nan
    if task=='reg': y=pd.to_numeric(pd.Series(y),errors='coerce').to_numpy(float); good=np.isfinite(y); X,y=X[good],y[good]
    else:
        labels,counts=np.unique(y.astype(str),return_counts=True); assert (counts>=8).all(), f'Rare class {counts}'
        assert (len(labels)==2 if task=='bin' else len(labels)>2), (name,labels); y=np.searchsorted(labels,y.astype(str))
    # Remove exact duplicate feature vectors before splitting to prevent cross-split duplicates.
    before=len(y); unique=~pd.DataFrame(X).duplicated().to_numpy(); X,y=X[unique],y[unique]
    if task!='reg':
        _,counts=np.unique(y,return_counts=True); assert (counts>=8).all(), f'Rare class after deduplication {counts}'
    assert len(y)>=150 and X.shape[1]>=2
    provenance=dict(id=id,name=name,task=task,family=family,metadata_url=url,data_url=data_url,metadata_sha256=sha(rawmeta),raw_sha256=sha(b),target=target,features=names,n=len(y),duplicates_removed=before-len(y),native_missing=float(np.isnan(X).mean()),license=md.get('license') or 'CHECK_UCI_DATASET_PAGE',dataset_page=f'https://archive.ics.uci.edu/dataset/{id}',uci_name=md.get('name'))
    return X,y,provenance

def split_data(X,y,task,seed,cap):
    # Dataset split is an evaluation-design operation; only source rows fit models and transforms.
    # Class labels may be used by evaluator for stratified sampling, never by target-time selector.
    ids=np.arange(len(y)); strat=y if task!='reg' else None
    tr,other=train_test_split(ids,test_size=.4,random_state=seed,stratify=strat)
    ref,tgt=train_test_split(other,test_size=.5,random_state=seed+1,stratify=y[other] if strat is not None else None)
    def capped(ix,n):
        if len(ix)<=n: return ix
        return train_test_split(ix,train_size=n,random_state=seed+2,stratify=y[ix] if strat is not None else None)[0]
    tr,ref,tgt=capped(tr,cap[0]),capped(ref,cap[1]),capped(tgt,cap[2]); assert not(set(tr)&set(ref) or set(tr)&set(tgt) or set(ref)&set(tgt))
    return tr,ref,tgt

class SourceTransform:
    def fit(self,X):
        # Nonempty/nonconstant column filtering and scale fit only on training rows.
        self.keep=np.array([np.isfinite(X[:,j]).sum()>=2 and np.nanstd(X[:,j])>1e-12 for j in range(X.shape[1])]); assert self.keep.sum()>=2
        z=X[:,self.keep]; self.med=np.nanmedian(z,axis=0); self.scale=np.nanstd(z,axis=0); self.scale=np.maximum(self.scale,1e-8)
        return self
    def transform(self,X): return np.clip((X[:,self.keep]-self.med)/self.scale,-20,20)

def mask_data(X,mech,rate,seed):
    g=rng(seed); n,p=X.shape; eligible=np.isfinite(X); M=np.zeros(X.shape,bool)
    if mech=='NATURAL': return X.copy()
    # First two features are protected anchors for controlled mechanisms except block/MNAR? protected in all.
    k=min(2,p-1); cols=np.arange(k,p); q=len(cols)
    if mech=='MCAR': probs=np.full((n,q),rate)
    elif mech in ('MAR','MAR_FLIP','MNAR'):
        if mech=='MNAR': score=np.nan_to_num(X[:,cols],nan=0.)
        else: score=np.repeat(np.nan_to_num(X[:,0],nan=0.)[:,None],q,axis=1)*(1 if mech=='MAR' else -1)
        # Fixed intercept calibrated to requested probability on present values; generator only.
        lo,hi=-20.,20.
        for _ in range(35):
            mid=(lo+hi)/2
            if expit(mid+1.5*score).mean()<rate: lo=mid
            else: hi=mid
        probs=expit((lo+hi)/2+1.5*score)
    elif mech=='BLOCK':
        # Shared row dropout on contiguous feature group; row marginal approximately rate.
        probs=np.full((n,q),rate); M[:,cols]=g.random((n,1))<rate; out=X.copy(); out[M]=np.nan; return out
    else: raise ValueError(mech)
    M[:,cols]=g.random((n,q))<probs; out=X.copy(); out[M]=np.nan; return out

def encoded(X): return np.column_stack([np.nan_to_num(X,nan=0.),np.isnan(X).astype(float)])
def model_input(X,action):
    if action in ('native_hgb','robust_hgb'): return X
    if 'indicator' in action or action=='robust_rf': return encoded(X)
    return np.nan_to_num(X,nan=0.)

def train_models(X,y,task,seed,source_natural=False):
    # Fixed action portfolio shared by every selector. Robust actions see augmented masks; same source labels.
    Xm=X if source_natural else mask_data(X,'MCAR',.10,seed)
    aug=np.concatenate([Xm,mask_data(X,'MCAR',.35,seed+1),mask_data(X,'MAR',.35,seed+2)])
    ya=np.tile(y,3); models={}
    for a in ACTIONS:
        xx,yy=(aug,ya) if a.startswith('robust') else (Xm,y)
        if 'hgb' in a: est=(HistGradientBoostingRegressor if task=='reg' else HistGradientBoostingClassifier)(max_iter=60,max_leaf_nodes=15,min_samples_leaf=10,l2_regularization=.2,random_state=seed)
        elif 'rf' in a: est=(RandomForestRegressor if task=='reg' else RandomForestClassifier)(n_estimators=48,min_samples_leaf=3,max_features=.7,n_jobs=1,random_state=seed)
        else: est=Ridge(alpha=10) if task=='reg' else LogisticRegression(C=1,max_iter=500,random_state=seed)
        est.fit(model_input(xx,a),yy); models[a]=est
    return models

def predict(models,X,task,classes):
    out=[]
    for a in ACTIONS:
        est=models[a]; xx=model_input(X,a)
        if task=='reg': out.append(est.predict(xx))
        else:
            p=est.predict_proba(xx); assert np.array_equal(est.classes_,classes),'A source split lacks classes'; out.append(p)
    return np.stack(out,axis=1)

def losses(pred,y,task,classes,scale):
    if task=='reg': return np.minimum(((pred-y[:,None])/scale)**2,1.)
    target=(y[:,None]==classes[None,:]).astype(float)
    return .5*((pred-target[:,None,:])**2).sum(axis=-1)

def replay_pair(Xr,yr,Xt,models,task,classes,scale,B,seed,conditional):
    g=rng(seed); n=len(Xt); p=Xr.shape[1]; masks=np.isnan(Xt); vals=[]; feats=[]; ls=[]; donors=[]
    k=min(2,p-1); R=encoded(Xr[:,:k]); T=encoded(Xt[:,:k]); nn=NearestNeighbors(n_neighbors=min(15,len(Xr))).fit(R).kneighbors(T,return_distance=False) if conditional else None
    for b in range(B):
        if conditional: idx=nn[np.arange(n),g.integers(0,nn.shape[1],n)]
        else: idx=g.integers(0,len(Xr),n)
        xr=Xr[idx].copy(); xr[masks]=np.nan # native reference missingness retained; exact mask match only for complete donor cells
        loss=losses(predict(models,xr,task,classes),yr[idx],task,classes,scale)
        vals.append(loss.mean(axis=0)); feats.append(encoded(xr)); ls.append(loss); donors.append(idx)
    return np.array(vals),np.concatenate(feats),np.concatenate(ls),np.concatenate(donors)

def evidence(Xr,yr,Xt,models,task,classes,scale,B,seed,natural=False):
    # No target labels, target outcomes, true target risks or generator mechanism are accepted here.
    Xs=Xr if natural else mask_data(Xr,'MCAR',.10,seed+1)
    Ls=losses(predict(models,Xs,task,classes),yr,task,classes,scale); s=Ls.mean(axis=0)
    U,fx,ly,don=replay_pair(Xr,yr,Xt,models,task,classes,scale,B,seed+2,False)
    C,_,_,_=replay_pair(Xr,yr,Xt,models,task,classes,scale,B,seed+3,True)
    u,c=U.mean(axis=0),C.mean(axis=0)
    # Outcome regression uses labelled source replay only; target labels are not accepted.
    orm=make_pipeline(StandardScaler(),Ridge(alpha=20.)).fit(fx,ly); o=np.clip(orm.predict(encoded(Xt)),0,1).mean(axis=0)
    # Source-vs-target domain classifier; transductive by design, no outcome labels or target-fitted preprocessing.
    xx=np.vstack([encoded(Xs),encoded(Xt)]); dom=np.r_[np.zeros(len(Xs)),np.ones(len(Xt))]
    ds=StandardScaler().fit(encoded(Xs)); dx=ds.transform(xx)
    dm=LogisticRegression(C=.2,max_iter=400,random_state=seed).fit(dx,dom)
    pp=np.clip(dm.predict_proba(dx)[:,1],.025,.975); w=np.clip(pp[:len(Xs)]/(1-pp[:len(Xs)])*len(Xs)/len(Xt),.05,10.); w/=w.sum()
    ip=w@Ls; ess=1/(np.sum(w*w)*len(Xs)); domain_auc=roc_auc_score(dom,pp)
    # Paired donor-cluster SE on replay loss differences, captures reference reuse; not target-risk CI.
    count=np.bincount(don,minlength=len(Xr)); sums=np.zeros((len(Xr),len(ACTIONS))); np.add.at(sums,don,ly)
    total=len(don); influence=(sums-count[:,None]*u)/total
    diff=influence[:,:,None]-influence[:,None,:]; se=np.sqrt((diff**2).sum(axis=0)*len(Xr)/max(1,len(Xr)-1))
    m=np.isnan(Xt); ms=np.isnan(Xs); order=np.sort(u)
    diag=dict(mask_mean=float(m.mean()),mask_gap=float(m.mean()-ms.mean()),mask_column_l1=float(np.abs(m.mean(0)-ms.mean(0)).mean()),mask_row_sd=float(m.mean(1).std()),mask_unique_fraction=float(len(np.unique(m,axis=0))/len(m)),domain_auc=float(domain_auc),ess_ratio=float(ess),rank_disagreement=float(np.mean(np.sign(u[:,None]-u[None,:])!=np.sign(c[:,None]-c[None,:]))),replay_gap=float(order[1]-order[0]),n_ref=len(Xr),n_target=len(Xt),n_features=Xr.shape[1])
    risks=dict(static_source=s,tmr_unconditional=u,tmr_conditional=c,outcome_regression=o,or_tmr_blend=.5*(u+o),stabilized_ipw=ip)
    for v in risks.values(): finite(v)
    return dict(risks={k:v.tolist() for k,v in risks.items()},se=se.tolist(),meta=diag)

def adaptive(ev,params,kind='full'):
    ow,cw,z,d=params; r={k:np.asarray(v) for k,v in ev['risks'].items()}; u,c,o,s=[r[x] for x in ('tmr_unconditional','tmr_conditional','outcome_regression','static_source')]; ss=int(s.argmin())
    if kind=='no_conditional': cw=0.
    if kind=='no_or': ow=0.
    # Downweight conditional estimator when domain overlap is poor.
    ess=ev['meta']['ess_ratio']; cw=cw*min(1.,ess/.5)
    blend=(1-ow-cw)*u+cw*c+ow*o; a=int(blend.argmin()); se=np.asarray(ev['se'])
    # Margin is a heuristic sensitivity proxy, not a certified confidence bound.
    contrasts=np.array([x[ss]-x[a] for x in (u,c,o)]); disagreement=float(contrasts.std())
    margin=z*se[ss,a]+d*disagreement
    if kind=='no_fallback': return a
    if kind=='no_disagreement': margin=z*se[ss,a]
    return a if blend[ss]-blend[a]>margin else ss

def basic_decisions(ev,seed):
    r=ev['risks']; out={k:int(np.argmin(v)) for k,v in r.items()}; out['random_control']=int(rng(seed).integers(len(ACTIONS))); return out

def feat(ev): return finite([ev['meta'][k] for k in FEATURES])
def train_meta(records):
    assert len({x['family'] for x in records})>=2
    X=np.stack([feat(x['evidence']) for x in records]); Y=np.stack([x['oracle'] for x in records]); Y=Y-Y.min(1,keepdims=True)
    scaler=StandardScaler().fit(X); z=scaler.transform(X); ridge=Ridge(alpha=50).fit(z,Y)
    fam=np.array([x['family'] for x in records]); avg=np.mean([Y[fam==f].mean(0) for f in sorted(set(fam))],axis=0)
    return scaler,z,Y,ridge,int(avg.argmin())
def meta_decisions(ev,fit):
    sc,z,Y,ridge,default=fit; x=sc.transform(feat(ev)[None,:]); idx=np.argsort(((z-x)**2).sum(1),kind='stable')[:min(15,len(z))]
    return {'fixed_dev_action':default,'fingerprint_knn':int(Y[idx].mean(0).argmin()),'meta_ridge':int(ridge.predict(x)[0].argmin())}

def tune(records):
    # Equal weight per development family. No confirmation records supplied.
    fam=sorted({x['family'] for x in records}); scores=[]
    for p in GRID:
        vals=[]
        for f in fam:
            ds=[x for x in records if x['family']==f]; vals.append(float(np.mean([x['oracle'][adaptive(x['evidence'],p)]-min(x['oracle']) for x in ds])))
        scores.append((float(np.mean(vals)),p))
    scores.sort(key=lambda t:(t[0],-t[1][2],-t[1][3],t[1][0],t[1][1]))
    return scores[0][1],scores

def run_split(X,y,task,train,ref,tgt,seed,settings,policy=None,meta=None,natural=False):
    tf=SourceTransform().fit(X[train]); Xtr,Xr,Xt=[tf.transform(X[idx]) for idx in (train,ref,tgt)]; ytr,yr=y[train],y[ref]
    classes=np.unique(ytr) if task!='reg' else np.array([]); scale=max(float(np.std(ytr)),1e-8) if task=='reg' else 1.
    models=train_models(Xtr,ytr,task,seed,natural); rows=[]
    for mech,rate in settings['scenarios']:
        s=seeded(seed,mech,rate); x= Xt if natural else mask_data(Xt,mech,rate,s)
        ev=evidence(Xr,yr,x,models,task,classes,scale,settings['B'],s,natural)
        dec=basic_decisions(ev,s)
        if policy is not None:
            dec.update(meta_decisions(ev,meta)); dec['adaptive']=adaptive(ev,policy)
            for kind in ('no_conditional','no_or','no_fallback','no_disagreement'): dec['adaptive_'+kind]=adaptive(ev,policy,kind)
        # Seal choices before oracle access. Function boundary plus perturbation self-test are not a universal leakage proof.
        decision_hash=sha(canonical(dec)); pred=predict(models,x,task,classes); oracle=losses(pred,y[tgt],task,classes,scale).mean(0)
        assert sha(canonical(dec))==decision_hash
        if policy is not None:
            check=basic_decisions(ev,s); check.update(meta_decisions(ev,meta)); check['adaptive']=adaptive(ev,policy)
            for kind in ('no_conditional','no_or','no_fallback','no_disagreement'): check['adaptive_'+kind]=adaptive(ev,policy,kind)
            # Recompute decisions after perturbing target outcomes; no y target supplied to the decision function.
            _=losses(pred,y[tgt][::-1],task,classes,scale).mean(0); assert check==dec
        assert np.isfinite(oracle).all() and np.all((oracle>=-1e-12)&(oracle<=1+1e-12))
        rows.append(dict(mechanism=mech,rate=rate,evidence=ev,choices=dec,decision_sha256=decision_hash,oracle=oracle.tolist(),n_train=len(train),n_ref=len(ref),n_target=len(tgt),loss='clipped_source_scaled_squared_error' if task=='reg' else 'half_multiclass_brier'))
    return rows

def natural_data(root):
    url='https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip'; b=get_cached(url,Path(root)/'beijing501.zip'); z=zipfile.ZipFile(io.BytesIO(b)); assert z.testzip() is None
    csvs={}
    for n in z.namelist():
        if n.lower().endswith('.zip'):
            zz=zipfile.ZipFile(io.BytesIO(z.read(n))); assert zz.testzip() is None
            csvs.update({a:zz.read(a) for a in zz.namelist() if a.lower().endswith('.csv')})
        elif n.lower().endswith('.csv'): csvs[n]=z.read(n)
    sites=['Aotizhongxin','Changping','Dingling']; result={}
    for station in sites:
        fn=next(n for n in csvs if 'PRSA_Data_'+station+'_' in n); d=pd.read_csv(io.BytesIO(csvs[fn]),na_values=['NA']); dt=pd.to_datetime(d[['year','month','day','hour']]); order=np.argsort(dt.to_numpy()); d=d.iloc[order].reset_index(drop=True); dt=dt.iloc[order].reset_index(drop=True)
        # Meteorology only; other pollutants excluded to avoid contemporaneous proxy outcome leakage.
        fs=['TEMP','PRES','DEWP','RAIN','WSPM']; y=pd.to_numeric(d['PM2.5'],errors='coerce').to_numpy(float); X=d[fs].apply(pd.to_numeric,errors='coerce').to_numpy(float); keep=np.isfinite(y); X,y,dt=X[keep],y[keep],dt[keep].reset_index(drop=True)
        result[station]=(X,y,dt,dict(name=station,family='beijing_air_quality',raw_sha256=sha(b),station_sha256=sha(csvs[fn]),data_url=url,dataset_page='https://archive.ics.uci.edu/dataset/501',features=fs,target='PM2.5',license='verify UCI CC BY 4.0 terms',native_missing=float(np.isnan(X).mean())))
    return result

def natural_splits(X,y,dt):
    tr0=np.flatnonzero(dt<'2014-07-01'); ref0=np.flatnonzero((dt>='2014-08-01')&(dt<'2015-01-01'))
    # One month separation; target quarters are disjoint. Source history fixed across quarters.
    def cap(ix,n,seed): return np.sort(rng(seed).choice(ix,min(n,len(ix)),replace=False))
    tr,ref=cap(tr0,1500,31),cap(ref0,400,32); assert len(tr)>=150 and len(ref)>=100
    for quarter in pd.period_range('2015Q1','2016Q4',freq='Q'):
        tar=np.flatnonzero((dt>=quarter.start_time)&(dt<=quarter.end_time)); assert len(tar)>=100
        yield str(quarter),tr,ref,cap(tar,400,seeded(str(quarter)))

def record_rows(records):
    selections=[]; action=[]
    for x in records:
        ev=x['evidence']; o=np.array(x['oracle']); key={k:x[k] for k in ['dataset','family','task','phase','seed','mechanism','rate','loss']}; key['env_id']=x['env_id']
        for method,a in x['choices'].items():
            selections.append(dict(**key,method=method,selected_action=ACTIONS[a],regret=float(o[a]-o.min()),oracle_risk=float(o[a]),best_risk=float(o.min()),hit=int(o[a]<=o.min()+1e-12),**ev['meta']))
        for method,risks in ev['risks'].items():
            for a,v in enumerate(risks): action.append(dict(**key,method=method,action=ACTIONS[a],estimated_risk=v,oracle_risk=o[a]))
    return pd.DataFrame(selections),pd.DataFrame(action)

def paired_stats(s,primary='adaptive',comparators=('tmr_unconditional','static_source','or_tmr_blend')):
    # Equal weight to collection families, not environments; no seed pseudoreplication.
    w=s.groupby(['family','method']).regret.mean().unstack(); out=[]; g=rng(8123)
    for c in comparators:
        if c not in w or primary not in w: continue
        d=(w[primary]-w[c]).dropna().to_numpy(); n=len(d)
        if not n: continue
        obs=d.mean(); boots=d[g.integers(0,n,(10000,n))].mean(1)
        signs=np.array(list(itertools.product([-1,1],repeat=n))) if n<=18 else g.choice([-1,1],size=(50000,n)); dist=(signs*d).mean(1)
        p=float(np.mean(np.abs(dist)>=abs(obs)-1e-12)); out.append(dict(comparator=c,n_family=n,delta_adaptive_minus_comparator=float(obs),ci_low=float(np.quantile(boots,.025)),ci_high=float(np.quantile(boots,.975)),p_signflip=p,worse_families=int((d>1e-12).sum()),better_families=int((d< -1e-12).sum())))
    if out:
        order=np.argsort([x['p_signflip'] for x in out]); prev=0.
        for i,j in enumerate(order): prev=max(prev,min(1.,out[j]['p_signflip']*(len(out)-i)));out[j]['p_holm']=prev
    return pd.DataFrame(out)
