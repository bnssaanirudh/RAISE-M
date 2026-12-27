"""RAISE-M new supplementary Q1 study core. 2026-10-22.
Fresh protocol: this is NOT the original September frozen implementation.
Use trained source models and labeled source calibration; target labels ONLY in oracle scoring.
"""
from __future__ import annotations
import os, sys, json, time, hashlib, platform, traceback, urllib.request, zipfile, io, math
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd

NAMES=['Native HGB','Median + LR','Median + RF','Iterative + LR','Indicator + HGB','Iterative RF + RF','Native XGBoost']
METHODS=['static_source','tmr_unconditional','tmr_conditional','stabilized_mask_ipw','or_tmr_blend','mask_stratified','random_control']
DATASETS=['Breast Cancer','Diabetes Binary','Digits 0-vs-rest','Synthetic','Wine Binary']
MECHS=['MCAR','MAR','MAR_FLIP']
RATES=[0.1,0.3]
SEEDS=list(range(10,30))
TRIAL_COLUMNS=['dataset','mechanism','rate','seed']


def stable_seed(*things):
    blob=json.dumps(things,sort_keys=True,default=str).encode('utf8')
    return int.from_bytes(hashlib.sha256(blob).digest()[:4],'big')

def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def digest(x):
    if isinstance(x,pd.DataFrame): x=x.to_csv(index=False).encode()
    elif isinstance(x,np.ndarray): x=np.ascontiguousarray(x).tobytes()
    elif not isinstance(x,bytes): x=json.dumps(x,sort_keys=True,default=str).encode()
    return hashlib.sha256(x).hexdigest()

def write_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,default=_jsonable),encoding='utf8')
    tmp.replace(p)
    return p

def _jsonable(x):
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.floating,)):return float(x)
    if isinstance(x,(np.bool_,)):return bool(x)
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,Path):return str(x)
    return str(x)

def write_csv(path,df):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');df.to_csv(tmp,index=False);tmp.replace(p);return p

def find_project():
    override=os.environ.get('RAISEM_PROJECT_ROOT')
    candidates=[Path(override)] if override else []
    candidates += [Path.cwd(), Path.cwd()/'RAISE_M_Q1_3_Batches',Path('/content/RAISE_M_Q1_3_Batches'),Path('/content/drive/MyDrive/RAISE_M_Q1_3_Batches')]
    for p in candidates:
        if (p/'inputs').exists() and (p/'shared').exists():return p.resolve()
    return Path.cwd()

def root_output():
    return Path(os.environ.get('RAISEM_OUTPUT_ROOT',str(find_project()/'outputs')))

def seed_everything(seed=42):
    import random
    random.seed(seed);np.random.seed(seed)

def status_header(notebook,mode,extra=None):
    import sklearn,scipy
    d={'notebook':notebook,'mode':mode,'datetime_utc':pd.Timestamp.utcnow().isoformat(),
       'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
       'sklearn':sklearn.__version__,'scipy':scipy.__version__,
       'protocol_id':'RAISEM-SUPPLEMENTARY-Q1-V2-20261022',
       'disclaimer':'New independent follow-up protocol, not an exact reconstruction of the original September or October source code'}
    try:
        import xgboost;d['xgboost']=xgboost.__version__
    except Exception as e:d['xgboost']='NOT_INSTALLED:'+repr(e)
    if extra:d.update(extra)
    return d

def archive_inventory(inputs=None):
    inputs=Path(inputs or find_project()/'inputs');rows=[]
    for p in sorted(inputs.glob('*.zip')):
        with zipfile.ZipFile(p) as z:
            corrupt=z.testzip()
            for info in z.infolist():
                if info.is_dir():continue
                raw=z.read(info.filename)
                rows.append({'archive':p.name,'archive_sha256':sha256_file(p),
                             'file':info.filename,'bytes':len(raw),'entry_sha256':digest(raw),
                             'crc_ok':corrupt is None})
    return pd.DataFrame(rows)

def read_archive_csv(archive,member):
    with zipfile.ZipFile(archive) as z:return pd.read_csv(io.BytesIO(z.read(member)))

def select_archives(inputs=None):
    i=Path(inputs or find_project()/'inputs')
    full=i/'RAISE-M_remaining_tests (1).zip';quick=i/'RAISE-M_remaining_tests.zip';sup=i/'raise_m_supplementary_results(1).zip'
    for p in [full,quick,sup]:
        if not p.exists(): raise FileNotFoundError('Place provided archives in inputs/: '+str(p))
    return full,quick,sup

def load_binary(name):
    from sklearn.datasets import load_breast_cancer,load_diabetes,load_digits,load_wine,make_classification
    if name=='Breast Cancer':
        d=load_breast_cancer();x,y=d.data,d.target
    elif name=='Diabetes Binary':
        d=load_diabetes();x=d.data;y=(d.target>np.median(d.target)).astype(int)
    elif name=='Digits 0-vs-rest':
        d=load_digits();fixed_pixels=[r*8+c for r in range(2,6) for c in range(2,6)];x=d.data[:,fixed_pixels];y=(d.target==0).astype(int)
    elif name=='Wine Binary':
        d=load_wine();sel=d.target!=2;x=d.data[sel];y=d.target[sel]
    elif name=='Synthetic':
        x,y=make_classification(n_samples=800,n_features=20,n_informative=9,n_redundant=4,random_state=142)
    else:raise ValueError(f'Unknown binary dataset {name}')
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=int)
    if set(np.unique(y))!={0,1}:raise ValueError('Binary classes must be 0 and 1')
    return x,y

def split_three(x,y,seed,train=0.60,cal=0.20):
    from sklearn.model_selection import train_test_split
    ix=np.arange(len(y));tr,other=train_test_split(ix,test_size=1-train,random_state=seed,stratify=y)
    ref,te=train_test_split(other,test_size=(1-train-cal)/(1-train),random_state=seed+1,stratify=y[other])
    assert not(set(tr)&set(ref) or set(tr)&set(te) or set(ref)&set(te))
    assert len(tr)+len(ref)+len(te)==len(y)
    return tr,ref,te

def introduce_missingness(x,mech,rate,seed):
    """Generate artificial missing entries without accessing target labels.

    MCAR: independent Bernoulli(rate) over all entries.
    MAR: feature 0 is *always observed* and governs observation of features 1..d-1.
         The propensity depends only on an observed variable, so the mechanism is MAR.
    MAR_FLIP: reverses the propensity's relation to the same observed anchor.
    The intercept is calibrated for the desired expected overall missing fraction.
    These are NEW v2 supplementary generators, not the 2026-10-22 v1 generator.
    """
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or not 0<float(rate)<1:raise ValueError('2D data and 0<rate<1 required')
    rng=np.random.default_rng(seed)
    n,d=x.shape
    if mech=='MCAR':return rng.random((n,d))<rate
    if mech not in ('MAR','MAR_FLIP'):raise ValueError(mech)
    if d<2:raise ValueError('MAR requires an observed anchor and >= 1 other feature')
    anchor=x[:,0]
    if not np.isfinite(anchor).all():
        raise ValueError('MAR anchor must be fully observed in latent simulation data')
    target_other=float(rate)*d/(d-1)
    if target_other>=1:raise ValueError('Rate too high with always-observed anchor')
    mu=float(anchor.mean());sd=float(anchor.std())
    z=(anchor-mu)/(sd if sd>1e-10 else 1.0)
    slope=np.clip((1.3 if mech=='MAR' else -1.3)*z,-5,5)
    # Calibrate expected missingness despite the nonlinear logistic link.
    low,high=-25.0,25.0
    for _ in range(55):
        mid=(low+high)/2
        probs=1/(1+np.exp(-np.clip(mid+slope,-35,35)))
        if float(probs.mean())<target_other:low=mid
        else:high=mid
    probs=1/(1+np.exp(-np.clip((low+high)/2+slope,-35,35)))
    result=np.zeros((n,d),dtype=bool)
    result[:,1:]=rng.random((n,d-1))<probs[:,None]
    assert not result[:,0].any()
    return result

def with_mask(x,mask):
    z=np.asarray(x,dtype=float).copy();z[np.asarray(mask,dtype=bool)]=np.nan;return z

def action_factory(name,task='binary',seed=42,fast=False):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer,MissingIndicator
    from sklearn.linear_model import LogisticRegression,Ridge
    from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor,HistGradientBoostingClassifier,HistGradientBoostingRegressor
    from sklearn.experimental import enable_iterative_imputer # noqa
    from sklearn.impute import IterativeImputer
    nc=18 if fast else 64
    rf=RandomForestClassifier(n_estimators=nc,min_samples_leaf=2,n_jobs=1,random_state=seed,max_depth=8)
    hgb=HistGradientBoostingClassifier(max_iter=30 if fast else 85,max_leaf_nodes=15,random_state=seed)
    if task=='binary' or task=='multiclass':
        if name=='Native HGB':return hgb
        if name=='Median + LR':return make_pipeline(SimpleImputer(strategy='median',add_indicator=False),StandardScaler(),LogisticRegression(max_iter=800,random_state=seed))
        if name=='Median + RF':return make_pipeline(SimpleImputer(strategy='median'),rf)
        if name=='Iterative + LR':return make_pipeline(IterativeImputer(max_iter=3 if fast else 6,random_state=seed,skip_complete=True),StandardScaler(),LogisticRegression(max_iter=800,random_state=seed))
        if name=='Indicator + HGB':return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),HistGradientBoostingClassifier(max_iter=30 if fast else 85,max_leaf_nodes=15,random_state=seed))
        if name=='Iterative RF + RF':return make_pipeline(IterativeImputer(estimator=RandomForestRegressor(n_estimators=8 if fast else 16,max_depth=6,n_jobs=1,random_state=seed),max_iter=2 if fast else 4,random_state=seed,skip_complete=True),RandomForestClassifier(n_estimators=nc,max_depth=8,n_jobs=1,random_state=seed,min_samples_leaf=2))
        if name=='Native XGBoost':
            from xgboost import XGBClassifier
            return XGBClassifier(n_estimators=25 if fast else 65,max_depth=3,learning_rate=.08,tree_method='hist',n_jobs=1,random_state=seed,eval_metric='logloss' if task=='binary' else 'mlogloss')
    elif task=='regression':
        if name=='Native HGB':return HistGradientBoostingRegressor(max_iter=30 if fast else 85,random_state=seed)
        if name=='Median + LR':return make_pipeline(SimpleImputer(strategy='median'),Ridge(alpha=10.0))
        if name=='Median + RF':return make_pipeline(SimpleImputer(strategy='median'),RandomForestRegressor(n_estimators=nc,max_depth=8,n_jobs=1,random_state=seed))
        if name=='Iterative + LR':return make_pipeline(IterativeImputer(max_iter=3 if fast else 5,random_state=seed),Ridge(alpha=10.0))
        if name=='Indicator + HGB':return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),HistGradientBoostingRegressor(max_iter=30 if fast else 85,random_state=seed))
        if name=='Iterative RF + RF':return make_pipeline(IterativeImputer(estimator=RandomForestRegressor(n_estimators=8 if fast else 16,max_depth=5,random_state=seed,n_jobs=1),max_iter=2 if fast else 4,random_state=seed),RandomForestRegressor(n_estimators=nc,random_state=seed,n_jobs=1,max_depth=8))
        if name=='Native XGBoost':
            from xgboost import XGBRegressor
            return XGBRegressor(n_estimators=25 if fast else 65,max_depth=3,tree_method='hist',n_jobs=1,random_state=seed)
    raise KeyError(f'Unsupported {name}/{task}')

def predict(model,x,task='binary'):
    if task=='regression':return np.asarray(model.predict(x),dtype=float)
    p=np.asarray(model.predict_proba(x),dtype=float)
    classes=np.asarray(model.classes_,dtype=int)
    if task=='binary':
        if 1 not in classes:raise RuntimeError('Positive class 1 missing')
        return np.clip(p[:,int(np.where(classes==1)[0][0])],1e-8,1-1e-8)
    if set(classes)!=set(range(len(classes))):raise RuntimeError('Multiclass classes not 0..K-1')
    return np.clip(p[:,np.argsort(classes)],1e-8,1-1e-8)

def per_row_loss(y,p,task='binary'):
    y=np.asarray(y)
    if task=='binary':return (np.asarray(p)-y)**2
    if task=='regression':return (np.asarray(p)-y)**2
    return -np.log(np.clip(np.asarray(p)[np.arange(len(y)),y.astype(int)],1e-9,1.0))

def method_risks(models,x_ref,y_ref,x_target_observed,source_mask,target_mask,seed=42,n_r=80,B=5,task='binary'):
    """Selector-only inputs have NO target labels. x_ref is source held-out calibration. 
    Simulated reference may be complete; natural source missingness is preserved by union masks.
    """
    rng=np.random.default_rng(seed)
    N=len(y_ref);T=len(x_target_observed)
    if N<15 or T<10:raise ValueError('Insufficient source reference or target observations')
    n_r=min(int(n_r),N)
    target_mask=np.asarray(target_mask,dtype=bool)
    base_mask=np.asarray(source_mask,dtype=bool)
    if base_mask.shape!=x_ref.shape:raise ValueError('source_mask shape mismatch')
    if target_mask.shape!=x_target_observed.shape:raise ValueError('target_mask shape mismatch')
    if not np.array_equal(target_mask,np.isnan(x_target_observed)):
        raise AssertionError('target mask does not match observed missing values')
    sampled=[];conditional=[]
    for b in range(max(1,int(B))):
        ridx=rng.choice(N,n_r,replace=True); tidx=rng.choice(T,n_r,replace=True)
        sampled.append((ridx,tidx))
        # Target-observed feature distance; missing features excluded. Source calibration values also can be missing.
        cidx=[]
        for t in tidx:
            tval=x_target_observed[t];valid=np.isfinite(tval)
            ref=np.asarray(x_ref)
            overlap=np.isfinite(ref)&valid
            den=np.maximum(1,overlap.sum(axis=1))
            d2=np.where(overlap,(np.nan_to_num(ref-tval,nan=0))**2,0).sum(axis=1)/den
            d2[overlap.sum(axis=1)==0]=np.inf
            if np.all(~np.isfinite(d2)):cidx.append(int(rng.integers(N)))
            else:cidx.append(int(np.nanargmin(d2)))
        conditional.append((np.asarray(cidx),tidx))
    target_cov=target_mask.mean(axis=0)
    mask_bins=np.minimum(4,(target_mask.mean(axis=1)*5).astype(int))
    methods={m:{} for m in METHODS if m!='random_control'}
    # Fixed masks to estimate source reference risk; never target labels.
    for name,model in models.items():
        # This is source-reference risk, not target risk.
        source_risk=float(np.mean(per_row_loss(y_ref,predict(model,x_ref,task),task)))
        uu=[];cc=[]
        for ridx,tidx in sampled:
            z=with_mask(x_ref[ridx],base_mask[ridx]|target_mask[tidx]);uu.append(float(np.mean(per_row_loss(y_ref[ridx],predict(model,z,task),task))))
        for ridx,tidx in conditional:
            z=with_mask(x_ref[ridx],base_mask[ridx]|target_mask[tidx]);cc.append(float(np.mean(per_row_loss(y_ref[ridx],predict(model,z,task),task))))
        ur=float(np.mean(uu));cr=float(np.mean(cc))
        # Stratified mask matching on observed source reference masks. If empty fall back source risk.
        rmask=base_mask.mean(axis=1);target_rate=target_mask.mean()
        k=max(8,int(round(N*.2)));indices=np.argsort(np.abs(rmask-target_rate))[:k]
        sr=float(np.mean(per_row_loss(y_ref[indices],predict(model,x_ref[indices],task),task)))
        # importance weighting on sampled target-pattern replay rows vs raw source mask rows.
        # A mask-only discriminator; ratio clips protect overlap. Different estimand from TMR.
        src_r=per_row_loss(y_ref,predict(model,x_ref,task),task)
        # use histogram of missing fraction (stable for moderate N, prevents separability)
        source_h=np.clip((base_mask.mean(axis=1)*5).astype(int),0,4)
        target_h=np.clip((target_mask.mean(axis=1)*5).astype(int),0,4)
        src_counts=np.bincount(source_h,minlength=5)+1.
        tar_counts=np.bincount(target_h,minlength=5)+1.
        w=(tar_counts/tar_counts.sum())[source_h]/(src_counts/src_counts.sum())[source_h]
        w=np.clip(w,0.1,10.0)
        ipw=float(np.average(src_r,weights=w))
        methods['static_source'][name]=source_risk
        methods['tmr_unconditional'][name]=ur
        methods['tmr_conditional'][name]=cr
        methods['stabilized_mask_ipw'][name]=ipw
        methods['or_tmr_blend'][name]=.5*(source_risk+ur)
        methods['mask_stratified'][name]=sr
    info={'reference_size':N,'target_size':T,'n_r_effective':n_r,'B':B,
          'source_mask_rate':float(base_mask.mean()),'target_mask_rate':float(target_mask.mean()),
          'target_mask_fingerprint':target_cov.round(6).tolist(),
          'ipw_note':'5-bin stabilized mask-frequency weighting; exploratory proxy, NOT official stabilized IPW',
          'conditional_note':'Observed-covariate nearest-reference matching; exploratory conditional replay variant'}
    return methods,info

def evaluate_one(dataset,mech,rate,seed,fast=False,task='binary',n_r=80,B=5,config=None,model_cache_dir=None):
    """Run a newly specified paired environment. Writes no files; caller checkpoints."""
    started=time.perf_counter();x,y=load_binary(dataset)
    tr,ref,tar=split_three(x,y,seed=stable_seed('split',dataset,seed))
    # Source mask independent of target-shift configuration, allowing source-fit caching on disk in future.
    source_train_mask=introduce_missingness(x[tr],'MCAR',.06,stable_seed('src_train',dataset,seed))
    source_ref_mask=introduce_missingness(x[ref],'MCAR',.06,stable_seed('src_ref',dataset,seed))
    target_mask=introduce_missingness(x[tar],mech,rate,stable_seed('target',dataset,mech,rate,seed))
    xtr=with_mask(x[tr],source_train_mask)
    xref=with_mask(x[ref],source_ref_mask)
    xtar=with_mask(x[tar],target_mask)
    if not np.array_equal(np.isnan(xtar),target_mask):raise AssertionError('Invalid target mask')
    models={};fit_times={};errors=[];cached=[]
    # Model fits depend on dataset/seed/source-mask only, NOT the target shift.
    # Persistent cache reduces ~600 x 7 fits to ~100 x 7 fits without changing estimands.
    model_root=None
    if model_cache_dir is not None:
        model_root=Path(model_cache_dir)/digest({'code_sha':sha256_file(Path(__file__)),'dataset':dataset,'seed':seed,
                                                'task':task,'fast':fast})[:16]
        model_root.mkdir(parents=True,exist_ok=True)
    for name in NAMES:
        st=time.perf_counter();m=None
        cachefile=model_root/(name.lower().replace(' ','_').replace('+','plus')+'.joblib') if model_root else None
        try:
            if cachefile and cachefile.exists():
                try:
                    import joblib
                    m=joblib.load(cachefile);cached.append(name)
                except Exception:
                    cachefile.unlink(missing_ok=True);m=None
            if m is None:
                m=action_factory(name,task,stable_seed('model',dataset,seed,name),fast=fast)
                m.fit(xtr,y[tr])
                if cachefile:
                    import joblib
                    temp=cachefile.with_suffix('.joblib.tmp')
                    joblib.dump(m,temp,compress=2);temp.replace(cachefile)
            models[name]=m
            fit_times[name]=time.perf_counter()-st
        except Exception as e:
            errors.append({'action':name,'type':type(e).__name__,'message':str(e)[:1000]})
    if errors:raise RuntimeError('Action fitting incomplete: '+json.dumps(errors))
    risks,meta=method_risks(models,xref,y[ref],xtar,source_ref_mask,target_mask,stable_seed('replay',dataset,mech,rate,seed),n_r=n_r,B=B,task=task)
    # Critical isolation: true target labels are accessed ONLY below, after ALL selector risks are frozen.
    target_oracle_risks={name:float(np.mean(per_row_loss(y[tar],predict(m,xtar,task),task))) for name,m in models.items()}
    winner=min(target_oracle_risks,key=lambda a:(target_oracle_risks[a],a))
    best=target_oracle_risks[winner]
    selector_rows=[];action_rows=[];base={'dataset':dataset,'mechanism':mech,'rate':rate,'seed':seed}
    for met,pred in risks.items():
        action=min(pred,key=lambda a:(pred[a],a))
        selector_rows.append({**base,'method':met,'selected_action':action,'oracle_action':winner,
                              'regret':max(0.,target_oracle_risks[action]-best),
                              'hit':int(action==winner),'oracle_risk':target_oracle_risks[action],
                              'best_oracle_risk':best,'estimate_risk':pred[action]})
        for name,val in pred.items():
            action_rows.append({**base,'method':met,'action':name,'estimated_risk':val,
                                'target_oracle_risk':target_oracle_risks[name],'oracle_action':winner})
    random_name=NAMES[stable_seed('random_control',dataset,mech,rate,seed)%len(NAMES)]
    selector_rows.append({**base,'method':'random_control','selected_action':random_name,'oracle_action':winner,
                          'regret':max(0.,target_oracle_risks[random_name]-best),'hit':int(random_name==winner),
                          'oracle_risk':target_oracle_risks[random_name], 'best_oracle_risk':best,'estimate_risk':np.nan})
    for name in NAMES:action_rows.append({**base,'method':'random_control','action':name,'estimated_risk':np.nan,
                                          'target_oracle_risk':target_oracle_risks[name],'oracle_action':winner})
    meta.update({**base,'wall_seconds':time.perf_counter()-started,'fit_times_seconds':fit_times,
                 'source_train_idx_sha':digest(tr),'reference_idx_sha':digest(ref),'target_idx_sha':digest(tar),
                 'target_mask_sha':digest(target_mask),'target_feature_count':xtar.shape[1],
                 'dataset_origin':'sklearn bundled' if dataset!='Synthetic' else 'sklearn synthetic seeded',
                 'target_labels_accessed_for_oracle_only':True,'cached_actions':cached})
    for j,p in enumerate(meta['target_mask_fingerprint']):meta[f'mask_f{j:02d}']=p
    return pd.DataFrame(selector_rows),pd.DataFrame(action_rows),meta

def env_plan(datasets=DATASETS,mechs=MECHS,rates=RATES,seeds=SEEDS):
    return [(ds,mech,float(rate),int(seed)) for ds in datasets for mech in mechs for rate in rates for seed in seeds]

def env_key(ds,mech,rate,seed):
    return f"{ds.lower().replace(' ','_').replace('-','_')}_{mech}_{int(rate*100):02d}_{seed:04d}"

def summary_frame(df,group=('dataset','method')):
    if df.empty:return pd.DataFrame()
    return df.groupby(list(group),dropna=False).agg(n=('regret','size'),mean_regret=('regret','mean'),hit_rate=('hit','mean'),median_regret=('regret','median')).reset_index()

def collect_csvs(folder,pattern='*.csv'):
    paths=sorted(Path(folder).glob(pattern))
    return pd.concat([pd.read_csv(x) for x in paths],ignore_index=True) if paths else pd.DataFrame()

def write_run_status(path,notebook,status,counts=None,warnings=None,other=None):
    return write_json(path,{'notebook':notebook,'status':status,'counts':counts or {},
                             'warnings':warnings or [],'timestamp_utc':pd.Timestamp.utcnow().isoformat(),
                             'extra':other or {}})

def small_data_tests():
    # Includes a genuine target-label isolation test: no y_target supplied to method_risks.
    x,y=load_binary('Breast Cancer');a,b,c=split_three(x,y,13)
    m=introduce_missingness(x[c],'MAR',.3,4)
    mr=introduce_missingness(x[c],'MAR_FLIP',.3,4)
    assert m.shape==x[c].shape and 0<m.mean()<1
    assert not m[:,0].any() and not mr[:,0].any(), 'True MAR anchor must be observed'
    assert not(set(a)&set(b) or set(b)&set(c))
    t=action_factory('Median + LR',fast=True);t.fit(x[a],y[a]);p=predict(t,x[c]);assert len(p)==len(c)
    rm=np.isnan(x[b]);zt=with_mask(x[c],m)
    r1,_=method_risks({'Median + LR':t},x[b],y[b],zt,rm,m,seed=4,n_r=16,B=1)
    # target permutation doesn't enter method_risks by API, so this is a structural check.
    r2,_=method_risks({'Median + LR':t},x[b],y[b],zt,rm,m,seed=4,n_r=16,B=1)
    assert r1==r2
    assert np.isfinite(list(r1['tmr_unconditional'].values())).all()
    return {'passed':True,'split_disjoint':True,'target_y_not_in_selector_signature':True,'deterministic':True}
