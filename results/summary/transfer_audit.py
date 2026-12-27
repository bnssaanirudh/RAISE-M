"""Archived action-risk validation, not fresh model training. Run from checkout
with original archives directory as argument; exports per-environment and cluster summaries.
"""
import sys, pathlib, zipfile, itertools, json
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.stats import wilcoxon
ROOT=pathlib.Path(sys.argv[1]); OUT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'external/missingfps'))
from meta.knowledge_store import MetaKnowledgeStore
from meta.recommender import WeightedKNNRecommender
from fingerprint import static as upstream_static
THRESHOLDS=(0,.001,.0025,.005,.01,.02)
def loadzip(z,suffix):
    with zipfile.ZipFile(z) as f:
        return pd.read_csv(f.open(next(n for n in f.namelist() if n.endswith('/'+suffix))))
def panel(a,s,keys,group,riskcol):
    a=a[a.method.eq('tmr_unconditional')].copy()
    s=s[s.method.isin(['static_source','tmr_unconditional'])]
    mat=a.pivot(index=keys,columns='action',values='estimated_risk')
    risks=a.pivot(index=keys,columns='action',values=riskcol).loc[mat.index]
    sel=s.pivot(index=keys,columns='method',values='selected_action').loc[mat.index]
    reg=s.pivot(index=keys,columns='method',values='regret').loc[mat.index]
    ix=np.arange(len(mat)); static=sel.static_source; tmr=sel.tmr_unconditional
    assert not mat.isna().any().any() and not risks.isna().any().any()
    assert set(mat.columns)==set(risks.columns)
    static_i=mat.columns.get_indexer(static); tmr_i=mat.columns.get_indexer(tmr)
    assert min(static_i)>=0 and min(tmr_i)>=0
    val=mat.to_numpy(); r=risks.to_numpy(); best=r.min(axis=1)
    assert np.allclose(val[ix,tmr_i],val.min(axis=1),atol=1e-10)
    assert np.allclose(r[ix,static_i]-best,reg.static_source,atol=1e-10)
    assert np.allclose(r[ix,tmr_i]-best,reg.tmr_unconditional,atol=1e-10)
    info=mat.reset_index()[keys].copy()
    info['cluster']=group(info)
    info['static_action']=static.values
    info['tmr_action']=tmr.values
    info['gain']=val[ix,static_i]-val[ix,tmr_i]
    info['static_regret']=reg.static_source.values
    info['tmr_regret']=reg.tmr_unconditional.values
    assert (info.gain>=-1e-10).all()
    return info,risks
def cluster_ci(delta,clusters):
    means=pd.DataFrame({'delta':delta,'cluster':clusters}).groupby('cluster').delta.mean().to_numpy()
    if len(means)==1: return means[0],np.nan,np.nan,1
    rng=np.random.default_rng(20261222)
    boot=rng.choice(means,size=(20000,len(means)),replace=True).mean(axis=1)
    return means.mean(),*np.quantile(boot,[.025,.975]),len(means)
def audit(name,info):
    rows=[]; cs=[]; detail=[]
    for t in THRESHOLDS:
        sw=info.gain.gt(t)&info.static_action.ne(info.tmr_action)
        regret=np.where(sw,info.tmr_regret,info.static_regret); d=regret-info.static_regret
        m,lo,hi,k=cluster_ci(d,info.cluster)
        rows.append(dict(protocol=name,threshold=t,n=len(info),clusters=k,static_regret=info.static_regret.mean(),mean_regret=regret.mean(),switches=int(sw.sum()),harmed=int((d>1e-12).sum()),improved=int((d< -1e-12).sum()),switch_rate=sw.mean(),harm_rate=(d>1e-12).mean(),improvement_rate=(d< -1e-12).mean(),equal_cluster_delta=m,ci_lower=lo,ci_upper=hi))
        v=info.copy();v['threshold']=t;v['protocol']=name;v['switch']=sw;v['selected_regret']=regret;v['delta']=d
        detail.append(v)
        cs.append(v.groupby(['protocol','threshold','cluster']).agg(n=('gain','size'),static=('static_regret','mean'),selected=('selected_regret','mean'),delta=('delta','mean'),switches=('switch','sum'),harm=('delta',lambda x:(x>1e-12).sum())).reset_index())
    return rows,pd.concat(cs),pd.concat(detail)
qz=ROOT/'evidence_inputs/Q1_01_OPENML_324_PAPER_ACTUAL_RESULTS.zip'
qa=loadzip(qz,'action_level.csv'); qs=loadzip(qz,'selection.csv'); qm=loadzip(qz,'mask_metadata.csv')
qk=['dataset','mechanism','rate','seed']
q,qr=panel(qa,qs,qk,lambda x:x.dataset,'target_oracle_risk'); assert len(q)==324
va=pd.read_csv(ROOT/'v4/all_action_risks.csv'); vs=pd.read_csv(ROOT/'v4/all_selections.csv')
vk=['env_id','dataset','family','phase','seed','mechanism','rate']
v,vr=panel(va,vs,vk,lambda x:x.family,'oracle_risk');assert len(v)==2034
results=[]; groups=[]; details=[]
for name,frame in [('Q1',q),('V4_binary_non_MNAR',v[(v.phase=='confirmation')&(v.mechanism!='MNAR')]),('V4_natural',v[v.phase=='natural']),('V4_multiclass',v[v.phase=='multiclass']),('V4_regression',v[v.phase=='regression'])]:
    r,c,d=audit(name,frame);results+=r;groups.append(c);details.append(d)
pd.DataFrame(results).to_csv(OUT/'transfer_margin_summary.csv',index=False)
pd.concat(groups).to_csv(OUT/'transfer_margin_clusters.csv',index=False)
pd.concat(details).to_csv(OUT/'transfer_margin_rows.csv',index=False)
# Upstream weighted-kNN component adaptation; no official feature extraction,
# AUC, SARA significance weighting, or EHR portfolio. 1-risk is a positive utility,
# not AUC. Use only unlocked target-mask statistics and no target labels from held-out family.
def matched_knn(name,info,risks,features,meta,keys):
    info=info.merge(meta[keys+features],on=keys,validate='one_to_one')
    x=info[features].to_numpy(float)
    assert np.isfinite(x).all()
    risks=risks.reindex(pd.MultiIndex.from_frame(info[keys]))
    assert not risks.isna().any().any() and ((risks>=0)&(risks<=1+1e-12)).all().all()
    arr=risks.to_numpy(); actions=risks.columns.tolist()
    # Official code calls these AUCs internally. We explicitly supply 1-loss instead.
    # Names are mapped for diagnostic labels only (not decision logic).
    upstream_static.STATIC_DIM_NAMES=features
    rows=[]
    for cluster in sorted(info.cluster.unique()):
        train=np.flatnonzero(info.cluster.ne(cluster)); test=np.flatnonzero(info.cluster.eq(cluster))
        assert not set(info.iloc[train].cluster)&set(info.iloc[test].cluster)
        sc=StandardScaler().fit(x[train]); feat=sc.transform(x)
        kb=MetaKnowledgeStore()
        for i in train:
            kb.add(str(i),feat[i],{a:float(1-arr[i,j]) for j,a in enumerate(actions)},base_dataset=str(info.iloc[i].cluster))
        model=WeightedKNNRecommender(kb,k=3,use_significance=False)
        for i in test:
            pred=model.recommend(feat[i])
            assert all(int(n['dataset_name']) in train for n in pred.neighbours)
            act=pred.recommended_method; rg=float(arr[i,actions.index(act)]-arr[i].min())
            rows.append(dict(protocol=name,**info.iloc[i][keys].to_dict(),cluster=cluster,action=act,regret=rg,static_regret=info.iloc[i].static_regret,tmr_regret=info.iloc[i].tmr_regret,train_clusters=len(set(info.iloc[train].cluster)),neighbour_ids='|'.join(str(n['dataset_name']) for n in pred.neighbours)))
    out=pd.DataFrame(rows); assert len(out)==len(info)
    return out
qf=['target_mask_mean','target_mask_std','target_mask_p90','target_mask_max','target_mask_zero_fraction','source_mask_rate','mask_rate_gap','n_features','n_reference','n_target']
vmeta=vs[vs.method.eq('static_source')];vf=['mask_mean','mask_gap','mask_column_l1','mask_row_sd','mask_unique_fraction','domain_auc','ess_ratio','n_ref','n_target','n_features']
vsub=v[(v.phase=='confirmation')&(v.mechanism!='MNAR')].copy()
qknn=matched_knn('Q1',q,qr,qf,qm,qk)
vknn=matched_knn('V4_binary_non_MNAR',vsub,vr,vf,vmeta,vk)
k=pd.concat([qknn,vknn],ignore_index=True)
k.to_csv(OUT/'upstream_knn_rows.csv',index=False)
ks=[]
for name,g in k.groupby('protocol'):
    m,lo,hi,n=cluster_ci(g.regret-g.tmr_regret,g.cluster)
    ks.append(dict(protocol=name,n=len(g),clusters=n,upstream_core_regret=g.regret.mean(),static_regret=g.static_regret.mean(),tmr_regret=g.tmr_regret.mean(),equal_cluster_core_minus_tmr=m,ci_lower=lo,ci_upper=hi))
pd.DataFrame(ks).to_csv(OUT/'upstream_knn_summary.csv',index=False)
print(pd.DataFrame(results).query('threshold in [0,.005]').to_string(index=False))
print(pd.DataFrame(ks).to_string(index=False))
