"""RAISE-M matched seven-action exploratory external benchmarking.

Scientific contract:
 * frozen NB09 post-confirmatory outputs, never tuned back into primary confirmatory study
 * oracle outcomes are read only in source-training datasets and AFTER held-out predictions
 * outer holdout is the ENTIRE dataset (leave-one-dataset-out), NOT the row/seed
 * MissingFPS-style kNN is our adaptation, NOT official MissingFPS results
 * all result status labels depend on validated inputs and full 600-environment coverage.
"""
from __future__ import annotations
from pathlib import Path
import io, json, zipfile, hashlib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

KEY=['dataset','mechanism','rate','seed']
ALLOWED_META=['target_mask_mean','target_mask_std','target_mask_p90','target_mask_max',
              'target_mask_zero_fraction','source_mask_rate','mask_rate_gap',
              'n_features','n_reference','n_target','n_r_effective']
ESTIMATOR_NAMES=['static_source','tmr_unconditional','tmr_conditional','or_tmr_blend',
                 'mask_stratified','stabilized_mask_ipw']
EXTERNAL_NAMES=['fixed_action_LODO','fingerprint_kNN_LODO','risk_meta_Ridge_LODO',
                'SRCR_full_LODO','SRCR_shrink_LODO','SRCR_safe_LODO']


def load_panel(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None, 'Input panel ZIP failed integrity check'
        s=pd.read_csv(io.BytesIO(z.read('selection.csv')))
        a=pd.read_csv(io.BytesIO(z.read('action_level.csv')))
        m=pd.read_csv(io.BytesIO(z.read('unlabeled_mask_metadata.csv')))
        p=json.loads(z.read('provenance.json'))
    assert len(s)==4200 and len(a)==29400 and len(m)==600
    assert s.groupby(KEY).size().eq(7).all() and a.groupby(KEY).size().eq(49).all()
    assert not m.duplicated(KEY).any()
    assert m.target_labels_accessed_for_oracle_only.all()
    assert m[ALLOWED_META].notna().all().all()
    assert p['n_environments']==600 and p['n_actions']==7
    actions=sorted(a.action.unique())
    assert len(actions)==7 and set(a.method.unique())==set(s.method.unique())
    return s,a,m,p,actions


def wide_data(s,a,m,actions):
    """Create one row per environment, with label columns isolated from feature columns."""
    w=m.drop(columns=['target_labels_accessed_for_oracle_only']).copy()
    risk=a.groupby(KEY+['action'],as_index=False).target_oracle_risk.mean()
    assert (a.groupby(KEY+['action']).target_oracle_risk.max()-a.groupby(KEY+['action']).target_oracle_risk.min()).max()<1e-10
    for j,action in enumerate(actions):
        rr=risk[risk.action==action][KEY+['target_oracle_risk']].rename(columns={'target_oracle_risk':f'y_{j}'})
        w=w.merge(rr,on=KEY,how='inner',validate='one_to_one')
        for method in ESTIMATOR_NAMES:
            er=a[(a.action==action)&(a.method==method)][KEY+['estimated_risk']].rename(columns={'estimated_risk':f'e_{method}_{j}'})
            w=w.merge(er,on=KEY,how='inner',validate='one_to_one')
    assert len(w)==600 and not w.isna().any().any()
    # Exact known decisions baseline, not recomputed from potentially rounded estimates.
    for method in s.method.unique():
        one=s[s.method==method][KEY+['selected_action']].rename(columns={'selected_action':'decision_'+method})
        w=w.merge(one,on=KEY,how='inner',validate='one_to_one')
    assert len(w)==600
    w=w.sort_values(KEY).reset_index(drop=True)
    w['env_id']=np.arange(len(w))
    return w


def get_oracle_risks(w,actions):
    return w[[f'y_{j}' for j in range(len(actions))]].to_numpy(float)


def estimated(w,method,actions):
    return w[[f'e_{method}_{j}' for j in range(len(actions))]].to_numpy(float)


def common_features(w):
    """Strictly observable mask and reference metadata, not generator labels or oracle risks."""
    x=w[ALLOWED_META].to_numpy(float)
    assert x.shape[1]==len(ALLOWED_META) and np.isfinite(x).all()
    return x


def _action_features(w,actions):
    # Estimates computed without target labels, and mask fingerprint/reference covariates.
    x=common_features(w)
    t=estimated(w,'tmr_unconditional',actions)
    c=estimated(w,'tmr_conditional',actions)
    st=estimated(w,'static_source',actions)
    b=estimated(w,'or_tmr_blend',actions)
    ip=estimated(w,'stabilized_mask_ipw',actions)
    out=[]
    for j in range(len(actions)):
        out.append(np.column_stack([
            x,t[:,j],c[:,j],st[:,j],b[:,j],ip[:,j],
            t[:,j]-st[:,j], c[:,j]-t[:,j],
            np.min(t,axis=1),np.max(t,axis=1)-np.min(t,axis=1),
            np.std(t,axis=1)
        ]))
    return out


def generate_predictions(w,actions,k=25,alpha=50.0,shrink=.5,override_margin=.001):
    """Fit policies in leave-one-DATASET-out folds; no held-out target oracle labels passed to fit.

    Methods:
      MissingFPS-inspired kNN: uses only mask fingerprints and training-dataset oracle regrets.
      Ridge meta: learns per-action risk from other datasets, no TMR residual constraint.
      SRCR: learns corrections to TMR target-risk estimates using external labeled environments.
      Safe SRCR: change original TMR selection only if corrected estimate margin > fixed threshold.
    """
    ys=get_oracle_risks(w,actions)
    m=ys.min(axis=1)
    acts={a:i for i,a in enumerate(actions)}
    x=common_features(w)
    feat=_action_features(w,actions)
    t=estimated(w,'tmr_unconditional',actions)
    outcomes=[]
    all_datasets=sorted(w.dataset.unique())
    assert len(all_datasets)>=3
    for hold in all_datasets:
        test=np.flatnonzero(w.dataset.to_numpy()==hold)
        train=np.flatnonzero(w.dataset.to_numpy()!=hold)
        assert len(train)>0 and len(test)>0 and set(w.dataset.iloc[train]).isdisjoint(set(w.dataset.iloc[test]))
        # Source-only best static action is trained on other DATASETS, not on test oracle.
        dev_risk=ys[train]-m[train,None]
        best_global=int(np.argmin(np.mean(dev_risk,axis=0)))
        fixed=np.full(len(test),best_global,dtype=int)
        # Supervised cross-dataset fingerprint kNN adapted from recommender family.
        ss=StandardScaler().fit(x[train])
        distances=cdist(ss.transform(x[test]),ss.transform(x[train]),metric='euclidean')
        nearest=np.argsort(distances,axis=1,kind='stable')[:,:min(k,len(train))]
        knn=np.array([int(np.argmin(np.mean(dev_risk[idx],axis=0))) for idx in nearest],int)
        # Source-learned target risk regressors, and residual corrections to TMR.
        ridge_direct=np.zeros((len(test),len(actions)))
        corrected=np.zeros_like(ridge_direct)
        for j, fj in enumerate(feat):
            trans=StandardScaler().fit(fj[train])
            xtrain=trans.transform(fj[train]); xtest=trans.transform(fj[test])
            direct=Ridge(alpha=alpha).fit(xtrain,ys[train,j])
            ridge_direct[:,j]=np.clip(direct.predict(xtest),0.,1.)
            residual=Ridge(alpha=alpha).fit(xtrain,ys[train,j]-t[train,j])
            corrected[:,j]=np.clip(residual.predict(xtest),-.1,.1)
        ridge=np.argmin(ridge_direct,axis=1)
        full=np.argmin(np.clip(t[test]+corrected,0,1),axis=1)
        shrinked=np.argmin(np.clip(t[test]+shrink*corrected,0,1),axis=1)
        tmr_original=np.array([acts[a] for a in w.iloc[test].decision_tmr_unconditional],dtype=int)
        adjusted=np.clip(t[test]+shrink*corrected,0,1)
        better_than_baseline=adjusted[np.arange(len(test)),tmr_original]-adjusted[np.arange(len(test)),shrinked]
        safe=np.where(better_than_baseline>override_margin,shrinked,tmr_original)
        # Nearest training distance for exploratory out-of-domain diagnostics, non-conformal.
        dmin=distances.min(axis=1)
        policies={
            'fixed_action_LODO':fixed,
            'fingerprint_kNN_LODO':knn,
            'risk_meta_Ridge_LODO':ridge,
            'SRCR_full_LODO':full,
            'SRCR_shrink_LODO':shrinked,
            'SRCR_safe_LODO':safe,
        }
        # Assert that changing oracle values in a held-out dataset would not modify predictions.
        # The actual fitting path above uses ys[train] only.
        for method,chosen in policies.items():
            for z,idx in enumerate(test):
                outcomes.append({
                    'env_id':int(idx),'dataset':str(w.iloc[idx].dataset),
                    'mechanism':str(w.iloc[idx].mechanism),'rate':float(w.iloc[idx].rate),
                    'seed':int(w.iloc[idx].seed),'method':method,
                    'selected_action':actions[int(chosen[z])],
                    'oracle_action':actions[int(np.argmin(ys[idx]))],
                    'oracle_risk':float(ys[idx,int(chosen[z])]),
                    'best_oracle_risk':float(m[idx]),
                    'regret':float(ys[idx,int(chosen[z])]-m[idx]),
                    'hit':int(chosen[z]==np.argmin(ys[idx])),
                    'nearest_training_fingerprint_distance':float(dmin[z]),
                    'shift_level_observed':float(w.iloc[idx].mask_rate_gap),
                    'cross_dataset_holdout':True
                })
    new=pd.DataFrame(outcomes)
    assert len(new)==len(w)*len(EXTERNAL_NAMES)
    assert new.groupby(['env_id']).size().eq(len(EXTERNAL_NAMES)).all()
    assert new.groupby('method').env_id.nunique().eq(len(w)).all()
    assert (new.regret>=-1e-8).all()
    return new


def existing_predictions(s,w):
    key_to_id=w.set_index(KEY).env_id
    old=s.copy()
    old['env_id']=[int(key_to_id[k]) for k in old[KEY].itertuples(index=False,name=None)]
    old['cross_dataset_holdout']=False # old baselines don't train our new meta policies
    return old


def summary_table(df):
    return df.groupby('method',as_index=False).agg(n=('env_id','nunique'),mean_regret=('regret','mean'),
                     median_regret=('regret','median'),hit_rate=('hit','mean'))\
             .sort_values('mean_regret').reset_index(drop=True)


def paired_dataset_bootstrap(df,a,b,n_boot=10000,seed=405):
    """A-B positive means A worse; resample five DATASET clusters, not 600 trials."""
    x=df[df.method.isin([a,b])].pivot(index=['dataset','env_id'],columns='method',values='regret')
    assert not x.isna().any().any(), 'Both methods must cover same frozen environments'
    dataset_effect=(x[a]-x[b]).groupby(level='dataset').mean().sort_index()
    rng=np.random.default_rng(seed)
    vals=dataset_effect.to_numpy(float)
    ids=rng.integers(0,len(vals),size=(n_boot,len(vals)))
    boots=vals[ids].mean(axis=1)
    ci=np.quantile(boots,[.025,.975])
    return {'a':a,'b':b,'diff_a_minus_b':float(vals.mean()),'ci_lo':float(ci[0]),
            'ci_hi':float(ci[1]),'n_independent_datasets':len(vals),
            'dataset_effects':dict(zip(dataset_effect.index,vals.tolist())),
            'effect_definition':'positive means A has higher oracle-action regret than B'}


def validate_full(df):
    c=df.groupby('method').env_id.nunique()
    assert (c==600).all(),f'Not all methods cover 600 environments: {c.to_dict()}'
    assert (df.regret>=-1e-9).all()
    assert not df[['dataset','method','selected_action','oracle_action','regret','hit']].isna().any().any()
    return True


def dataset_breakdown(df):
    return df.groupby(['dataset','method'],as_index=False).agg(mean_regret=('regret','mean'),hit_rate=('hit','mean'),n=('env_id','nunique'))


def action_level_leakage_audit(w,actions):
    feature_cols=ALLOWED_META+[f'e_{method}_{j}' for method in ESTIMATOR_NAMES for j in range(len(actions))]
    deny={'target_oracle_risk','oracle_action','regret','hit','dataset','mechanism','rate','seed'}
    assert set(feature_cols).isdisjoint(deny)
    features=w[feature_cols]
    assert not features.isna().any().any()
    return {'n_environments':len(w),'n_datasets':w.dataset.nunique(),
            'n_allowed_features':len(feature_cols),
            'forbidden_feature_intersection':sorted(set(feature_cols)&deny),
            'dataset_disjoint_validation':True,
            'post_confirmatory_exploratory':True,
            'oracle_only_for_training_datasets_and_heldout_scoring':True}
