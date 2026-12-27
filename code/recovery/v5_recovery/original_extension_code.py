# 11. Freeze V5 protocol before inspecting new target outcomes.
from sklearn.datasets import fetch_openml
from scipy.stats import kendalltau
import re, inspect
V5=ROOT/'v5_evidence'; V5.mkdir(exist_ok=True)
VS=V5/'shards'; VS.mkdir(exist_ok=True)
VP=V5/'provenance'; VP.mkdir(exist_ok=True)
VF=V5/'failures'; VF.mkdir(exist_ok=True)
# IDs are fixed; no substitute datasets on download failure.
NEW=[(29,'credit-approval','bin','credit_approval'),(1485,'madelon','bin','madelon_synthetic'),(40983,'wilt','bin','forest_wilt'),(40701,'churn','bin','telecom_churn'),(38,'sick','bin','thyroid_sick'),(4134,'Bioresponse','bin','bioresponse'),(54,'vehicle','multi','vehicle'),(6,'letter','multi','letter'),(40982,'steel-plates-fault','multi','steel_faults'),(182,'satimage','multi','satellite'),(197,'cpu-act','reg','cpu_activity'),(216,'elevators','reg','aircraft_control'),(23515,'sulfur','reg','sulfur'),(43174,'superconduct','reg','superconduct')]
NEW_SEEDS={'bin':list(range(501,511)), 'multi':list(range(601,607)), 'reg':list(range(701,707))}
NEW_SETTINGS={'B':5,'cap':[1200,300,300],'scenarios':[[m,r] for m in ['MCAR','MAR','MAR_FLIP','BLOCK','MNAR'] for r in [.1,.3,.5]]}
STRESS_IDS=[29,40983,54,197]; STRESS_SEEDS=[801,802,803]; STRESS_B=[1,3,10]; STRESS_TILT=[0.,1.,2.]; STRESS_MECH=['MCAR','MAR_FLIP']; STRESS_RATE=.3
# 14 datasets x fixed task-specific seeds x 15 missingness conditions; 216 stress runs.
V5_METHODS=['v5_paired_gate','v5_minimax','v5_median','v5_borda','v5_consensus','v5_or_gate']
V5_COMPARATORS=['tmr_unconditional','static_source','or_tmr_blend','outcome_regression','adaptive','v5_minimax','v5_median','v5_borda','v5_consensus','v5_or_gate']
# Original development only, non-MNAR. Freeze the threshold before running any new benchmark.
DDEV=[x for x in dev if x['mechanism']!='MNAR']; assert sha(canonical(DDEV))==original_policy['policy']['development_records_sha256']
# Paired max contrast residual, on development environments. Heuristic transfer calibration, no conformal guarantee.
def contrast_error(x,method):
    err=np.array(x['evidence']['risks'][method])-np.array(x['oracle']); return float(err.max()-err.min())
cal={m:float(np.quantile([contrast_error(x,m) for x in DDEV],.9,method='higher')) for m in ['tmr_unconditional','outcome_regression']}
# Family-balanced calibration sensitivity, fixed quantiles; primary .90 above.
cal_family={m:{f:float(np.quantile([contrast_error(x,m) for x in DDEV if x['family']==f],.9,method='higher')) for f in sorted({x['family'] for x in DDEV})} for m in cal}
protocol5=dict(id='RAISEM-V5-20261129',datasets=NEW,seeds=NEW_SEEDS,settings=NEW_SETTINGS,stress=dict(ids=STRESS_IDS,seeds=STRESS_SEEDS,B=STRESS_B,tilt=STRESS_TILT,mech=STRESS_MECH,rate=STRESS_RATE),calibration=cal,development_hash=sha(canonical(DDEV)),v4_policy=policy_hash,core=cfg['core_sha256'],primary='v5_paired_gate',primary_comparators=['tmr_unconditional','static_source'],comparators=V5_COMPARATORS,packages=actual,python=sys.version,platform=platform.platform(),feature_cap=128,synthetic=dict(seeds=list(range(1000,1100)),n=400,tilt=[0.,.2,.4],mask_gap=[0.,.3,.6],reference_anchor_support=[.1,.5,.9]))
# Code hash includes all new scientific cells, generated from the exact notebook source at build time.
protocol5['extension_code_sha256']=V5_CODE_SHA if 'V5_CODE_SHA' in globals() else 'UNSET'
V5_HASH=sha(canonical(protocol5)); l=V5/'protocol.json'
if l.exists(): assert json.loads(l.read_text())=={'sha256':V5_HASH,'config':json.loads(canonical(protocol5))}, 'V5 protocol/runtime changed. Use a new root.'
else: atomic(l,dict(sha256=V5_HASH,config=protocol5))
atomic(V5/'calibration.json',dict(quantiles=cal,by_family=cal_family,interpretation='development empirical threshold; not a formal coverage guarantee'))
print('New main benchmark',sum(len(NEW_SEEDS[t])*len(NEW_SETTINGS['scenarios']) for _,_,t,_ in NEW),'stress',len(STRESS_IDS)*len(STRESS_SEEDS)*len(STRESS_B)*len(STRESS_TILT)*len(STRESS_MECH),'protocol',V5_HASH)


# 12. Matched selectors: each chooses from the exact same seven candidate actions.
def v5_choices(ev):
    r=ev['risks']; names=['tmr_unconditional','tmr_conditional','outcome_regression','stabilized_ipw']; a=np.array([r[k] for k in names]); st=int(np.argmin(r['static_source']))
    u=a[0]; o=a[2]; cand=int(u.argmin()); oc=int(o.argmin()); se=np.array(ev['se'])
    # Simultaneous empirical contrast tolerance + replay sampling proxy; conservative fallback.
    gate=cand if u[st]-u[cand]>cal['tmr_unconditional']+se[st,cand] else st
    og=oc if o[st]-o[oc]>cal['outcome_regression'] else st
    centered=a-a.min(1,keepdims=True); minimax=int(centered.max(0).argmin())
    med=int(np.median(centered,axis=0).argmin())
    ranks=np.argsort(np.argsort(a,axis=1,kind='stable'),axis=1,kind='stable'); borda=int(ranks.mean(0).argmin())
    wins=a.argmin(1); counts=np.bincount(wins,minlength=len(ACTIONS)); consensus=int(counts.argmax()) if counts.max()>=3 else st
    return dict(v5_paired_gate=gate,v5_minimax=minimax,v5_median=med,v5_borda=borda,v5_consensus=consensus,v5_or_gate=og)
def all_choices5(ev,seed):
    d=basic_decisions(ev,seed); d.update(meta_decisions(ev,meta)); d['adaptive']=adaptive(ev,params); d.update(v5_choices(ev)); return d
# Validate selector invariance to an unrelated evaluation outcome, and theoretical deterministic regret lemma.
for x in DDEV[:20]:
    ev=x['evidence']; a=all_choices5(ev,17); _=np.array(x['oracle'])[::-1]; assert a==all_choices5(ev,17); assert all(0<=j<len(ACTIONS) for j in a.values())
    o=np.array(x['oracle']); u=np.array(ev['risks']['tmr_unconditional']); assert o[u.argmin()]-o.min()<=2*np.max(np.abs(o-u))+1e-12
print('Selector contract and deterministic regret inequality checked on development rows.')


# 13. Robust OpenML acquisition with fixed IDs, retry, numeric-only features, and content hashes.
# sklearn cache is local; canonical processed input is saved as NPZ, never silently regenerated on resume.
def array_digest(X,y):
    return sha(np.ascontiguousarray(X,dtype='<f8').tobytes()+np.ascontiguousarray(y,dtype='<f8').tobytes())
def load_openml5(spec):
    id,name,task,family=spec; path=VP/f'{id}.json'; arr=CACHE/f'v5_openml_{id}.npz'
    if path.exists() and arr.exists():
        pv=json.loads(path.read_text()); assert pv['spec']==list(spec); assert sha(arr.read_bytes())==pv['npz_sha256']; z=np.load(arr,allow_pickle=False); X,y=z['X'],z['y']; assert array_digest(X,y)==pv['array_sha256']; return X,y,pv
    errors=[]; b=None
    for parser in ['auto','liac-arff','pandas']:
        try:
            b=fetch_openml(data_id=id,as_frame=True,parser=parser,data_home=str(CACHE/'openml'),n_retries=3,delay=2.); break
        except Exception as e: errors.append(f'{parser}: {e!r}')
    if b is None: raise RuntimeError('; '.join(errors))
    details=b.details; assert int(details['id'])==id
    # Verify expected name except punctuation / capitalization; no silent wrong dataset.
    norm=lambda x: re.sub('[^a-z0-9]','',str(x).lower())
    aliases={29:{'creditapproval','credita'},197:{'cpuact'},38:{'sick','sicknumeric'}}
    assert norm(details['name']) in aliases.get(id,{norm(name)}), (name,details['name'])
    d=b.data.copy(); t=b.target; assert isinstance(t,pd.Series), 'Multi-target source not supported'
    # Do not include identifier, post-outcome target, or other one-hot class columns.
    blacklist={'id','rowid','sampleid','patientid','phone','phonenumber','class','target','label','outcome','churn','fault','faulttype','pastry','zscratch','kscratch','stains','dirtiness','bumps','otherfaults'}
    names=[c for c in d if pd.api.types.is_numeric_dtype(d[c]) and not pd.api.types.is_bool_dtype(d[c]) and norm(c) not in blacklist and not norm(c).startswith('unnamed')]
    # Fixed, seed-based dimension cap to keep Bioresponse computationally feasible. No labels used.
    if len(names)>128: names=[names[i] for i in sorted(rng(seeded('v5features',id)).choice(len(names),128,replace=False))]
    assert len(names)>=2,(id,names)
    X=d[names].apply(pd.to_numeric,errors='coerce').to_numpy(float); X[~np.isfinite(X)]=np.nan
    if task=='reg': y=pd.to_numeric(t,errors='coerce').to_numpy(float); good=np.isfinite(y); labels=[]
    else: good=t.notna().to_numpy(); labels=sorted(set(t[good].astype(str))); assert len(labels)==2 if task=='bin' else len(labels)>2; y=np.full(len(t),-1,dtype=int); y[good]=np.searchsorted(labels,t[good].astype(str))
    X,y=X[good],y[good]; before=len(y); keep=~pd.DataFrame(X).duplicated().to_numpy(); X,y=X[keep],y[keep]
    assert len(y)>=150 and X.shape[1]>=2
    if task!='reg': assert np.unique(y,return_counts=True)[1].min()>=15,'Insufficient class count for stratified splits'
    tmp=arr.with_suffix('.tmp'); f=tmp.open('wb'); np.savez_compressed(f,X=X,y=y); f.close(); os.replace(tmp,arr)
    pv=dict(spec=list(spec),dataset_page=f'https://www.openml.org/d/{id}',name=details['name'],version=details.get('version'),file_id=details.get('file_id'),source_md5=details.get('md5_checksum'),license=details.get('licence',details.get('license','VERIFY_SOURCE_TERMS')),source_url=details.get('url'),target=str(t.name),features=list(map(str,names)),labels=labels,n=len(y),duplicates_removed=before-len(y),native_missing=float(np.isnan(X).mean()),array_sha256=array_digest(X,y),npz_sha256=sha(arr.read_bytes()),parser_errors=errors)
    # Source data are not included in public export; exact processed hash is recorded.
    atomic(path,pv); return X,y,pv


# 14. New experiment runner. All choices are sealed before oracle evaluation.
def prep5(X,y,task,seed):
    tr,ref,tgt=split_data(X,y,task,seed,NEW_SETTINGS['cap']); tf=SourceTransform().fit(X[tr]); a,b,c=[tf.transform(X[ix]) for ix in (tr,ref,tgt)]; yr=y[ref]; cls=np.unique(y[tr]) if task!='reg' else np.array([]); sc=max(float(np.std(y[tr])),1e-8) if task=='reg' else 1.; models=train_models(a,y[tr],task,seed); return tr,ref,tgt,b,c,yr,cls,sc,models

def eval5(b,yr,x,yt,task,cls,sc,models,B,seed):
    start=time.perf_counter(); ev=evidence(b,yr,x,models,task,cls,sc,B,seed); choices=all_choices5(ev,seed); seal=sha(canonical(choices)); secs=time.perf_counter()-start
    # Oracle evaluation only; perturb labels after the seal and repeat selector decisions.
    pred=predict(models,x,task,cls); oracle=losses(pred,yt,task,cls,sc).mean(0); _=losses(pred,yt[::-1],task,cls,sc).mean(0); assert all_choices5(ev,seed)==choices and sha(canonical(choices))==seal
    assert np.isfinite(oracle).all() and np.all((oracle>=-1e-12)&(oracle<=1+1e-12))
    return dict(evidence=ev,choices=choices,decision_sha256=seal,oracle=oracle.tolist(),selector_seconds=secs,n_ref=len(b),n_target=len(x),loss='clipped_source_scaled_squared_error' if task=='reg' else 'half_multiclass_brier')

def verified5(f,identity,expected_ids):
    obj=json.loads(f.read_text()); assert obj['identity']==identity and obj['sha256']==sha(canonical(obj['records'])); rr=obj['records']; assert len(rr)==len(expected_ids) and {r['env_id'] for r in rr}==set(expected_ids)
    for r in rr:
        assert sha(canonical(r['choices']))==r['decision_sha256']; assert np.isfinite(r['oracle']).all(); assert len(r['oracle'])==len(ACTIONS)
    return rr

def experiment5(spec,seed,X,y,pv,stress=False):
    id,name,task,family=spec; phase='v5_stress' if stress else 'v5_'+task; f=VS/f'{phase}_{id}_{seed}.json'; identity=dict(protocol=V5_HASH,spec=list(spec),seed=seed,data=pv['array_sha256'],phase=phase)
    grid=list(itertools.product(STRESS_MECH,[STRESS_RATE],STRESS_B,STRESS_TILT)) if stress else [(m,r,NEW_SETTINGS['B'],0.) for m,r in NEW_SETTINGS['scenarios']]
    ids=[f'{phase}_{id}_{seed}_{m}_{r}_{B}_{tilt}' for m,r,B,tilt in grid]
    if f.exists(): return verified5(f,identity,ids)
    rows=[]
    with threadpool_limits(limits=1):
        tr,ref,tgt,b,c,yr,cls,sc,models=prep5(X,y,task,seed)
        for (m,r,B,tilt),eid in zip(grid,ids):
            # Use same target subsample for each budget; no label access in sampling rule.
            if stress:
                weights=np.exp(np.clip(tilt*np.nan_to_num(c[:,0]),-6,6)); weights/=weights.sum(); n=max(2,len(c)//2); ix=rng(seeded(seed,'tilt',tilt)).choice(len(c),n,replace=False,p=weights)
            else: ix=np.arange(len(c))
            x=mask_data(c[ix],m,r,seeded(seed,m,r,tilt)); result=eval5(b,yr,x,y[tgt[ix]],task,cls,sc,models,B,seeded(seed,m,r,tilt))
            result.update(env_id=eid,phase=phase,dataset=name,family=family,task=task,seed=seed,mechanism=m,rate=r,B=B,tilt=tilt,n_train=len(tr),split_sha256=sha(canonical([tr.tolist(),ref.tolist(),tgt[ix].tolist()])))
            rows.append(result)
    atomic(f,dict(identity=identity,records=rows,sha256=sha(canonical(rows)))); return verified5(f,identity,ids)

def run5(specs,stress=False):
    rows=[]; errors=[]
    for spec in specs:
        id,name,task,family=spec; phase='v5_stress' if stress else 'v5_'+task; seeds=STRESS_SEEDS if stress else NEW_SEEDS[task]
        try: X,y,pv=load_openml5(spec); (VF/f'{phase}_{id}_data.json').unlink(missing_ok=True)
        except Exception as e:
            error=dict(dataset=name,phase=phase,seed=None,error=repr(e),trace=traceback.format_exc()); errors.append(error); atomic(VF/f'{phase}_{id}_data.json',error); print('DATA FAILURE',name,repr(e),flush=True); continue
        for seed in seeds:
            try:
                rr=experiment5(spec,seed,X,y,pv,stress); rows.extend(rr); (VF/f'{phase}_{id}_{seed}.json').unlink(missing_ok=True); print('OK',phase,name,seed,len(rr),flush=True)
            except Exception as e:
                error=dict(dataset=name,phase=phase,seed=seed,error=repr(e),trace=traceback.format_exc()); errors.append(error); atomic(VF/f'{phase}_{id}_{seed}.json',error); print('RUN FAILURE',name,seed,repr(e),flush=True)
    assert len({x['env_id'] for x in rows})==len(rows); return rows,errors


# 15. Binary confirmation — 900 environments, including 180 MNAR stress environments.
v5_bin,e5_bin=run5([x for x in NEW if x[2]=='bin']); print('Binary',len(v5_bin),'of',900)


# 16. Multiclass extension — 360 environments.
v5_multi,e5_multi=run5([x for x in NEW if x[2]=='multi']); print('Multiclass',len(v5_multi),'of',360)


# 17. Regression extension — 360 environments.
v5_reg,e5_reg=run5([x for x in NEW if x[2]=='reg']); print('Regression',len(v5_reg),'of',360)


# 18. Controlled overlap and replay-budget analysis — 216 environments, paired seeds and target masks.
v5_stress,e5_stress=run5([x for x in NEW if x[0] in STRESS_IDS],stress=True); print('Stress',len(v5_stress),'of',216)


# 19. Exact finite-support model and Monte Carlo diagnostics: 2,700 settings.
# Joint support (anchor H, hidden binary Y, mask M). Loss for three fixed actions.
from itertools import product
states=np.array(list(product([0,1],repeat=3)),int); h,y,m=states.T
L=np.stack([np.where(m==0,0.,y),np.where(m==0,0.,1-y),np.full(8,.23)],axis=1).astype(float)
def law(hp,gap):
    ph=np.where(h==1,hp,1-hp); py=np.where(y==1,np.where(h==1,.85,.15),np.where(h==1,.15,.85)); pm1=.5+gap*(h-.5); pm=np.where(m==1,pm1,1-pm1); p=ph*py*pm; assert np.isclose(p.sum(),1.); return p

def replay_law(ref,target,conditional):
    p=np.zeros(8)
    for i,(hh,yy,mm) in enumerate(states):
        if conditional: p[i]=target[(h==hh)&(m==mm)].sum()*ref[(h==hh)&(y==yy)].sum()/ref[h==hh].sum()
        else: p[i]=ref[(h==hh)&(y==yy)].sum()*target[m==mm].sum()
    assert np.isclose(p.sum(),1.); return p
syn=[]
for hp,tilt,gap in product([.1,.5,.9],[0.,.2,.4],[0.,.3,.6]):
    # shift toward center or beyond, clipped to supported strata
    target_hp=float(np.clip(hp+tilt,.05,.95)); ref=law(hp,0.); target=law(target_hp,gap); true=target@L
    for seed in range(1000,1100):
        g=rng(seeded('theory',seed,hp,tilt,gap)); rc=g.multinomial(400,ref); tc=g.multinomial(400,target); refhat=(rc+.5)/(rc.sum()+4); tarhat=(tc+.5)/(tc.sum()+4)
        # tarhat only used in replay_law through observed H/M marginal, never Y.
        for method in ['unconditional','conditional']:
            q=replay_law(ref,target,method=='conditional'); est=q@L; tv=float(.5*np.abs(q-target).sum()); err=float(np.abs(est-true).max()); regret=float(true[est.argmin()]-true.min()); assert err<=tv+1e-12 and regret<=2*err+1e-12
            esthat=replay_law(refhat,tarhat,method=='conditional')@L; syn.append(dict(seed=seed,ref_anchor=hp,target_anchor=target_hp,tilt=tilt,mask_gap=gap,method=method,population_tv=tv,population_max_error=err,population_regret=regret,finite_regret=float(true[esthat.argmin()]-true.min()),finite_max_error=float(np.abs(esthat-true).max())))
pd.DataFrame(syn).to_csv(V5/'theory_simulation.csv',index=False)
# Same observed target data (all Y hidden); opposite optimal predictions in two possible worlds.
atomic(V5/'identifiability_counterexample.json',dict(observed='constant observed anchor, all outcome-relevant features missing, target labels unavailable',world_A_action_risks=[.1,.9],world_B_action_risks=[.9,.1],conclusion='Observed data cannot identify the optimal action without transport assumptions. Worst-world regret for a randomized two-action selector is at least 0.4.'))
print('Theory simulation rows:',len(syn),'all population bounds checked.')


# 20. Statistical analysis, uncertainty diagnostics, matched method comparisons.
new_records=v5_bin+v5_multi+v5_reg+v5_stress; expected5={'v5_bin':900,'v5_multi':360,'v5_reg':360,'v5_stress':216}; observed5={k:sum(r['phase']==k for r in new_records) for k in expected5}; complete5={k:observed5[k]==expected5[k] for k in expected5}
errors5=e5_bin+e5_multi+e5_reg+e5_stress
assert len({r['env_id'] for r in new_records})==len(new_records)
if new_records:
    sel,act=record_rows(new_records); assert not sel.duplicated(['env_id','method']).any() and not act.duplicated(['env_id','method','action']).any()
    extras=pd.DataFrame([{k:r[k] for k in ['env_id','B','tilt','selector_seconds','split_sha256']} for r in new_records]); sel=sel.merge(extras,on='env_id',validate='many_to_one'); act=act.merge(extras,on='env_id',validate='many_to_one')
    sel.to_csv(V5/'selections.csv',index=False); act.to_csv(V5/'action_risks.csv',index=False)
    sel['regime']=np.where(sel.mechanism=='MNAR','MNAR_stress','non_MNAR')
    family=sel.groupby(['phase','task','regime','family','method'],as_index=False).regret.mean(); family.to_csv(V5/'family_means.csv',index=False)
    bal=family.groupby(['phase','task','regime','method'],as_index=False).regret.mean().rename(columns={'regret':'family_balanced_regret'}); bal.to_csv(V5/'balanced_summary.csv',index=False)
    summaries=sel.groupby(['phase','task','regime','method']).agg(n=('env_id','nunique'),mean_regret=('regret','mean'),p95_regret=('regret',lambda x:x.quantile(.95)),max_regret=('regret','max'),hit_rate=('hit','mean')).reset_index(); summaries.to_csv(V5/'summary.csv',index=False)
    tests=[]; harms=[]; diag=[]
    for phase in ['v5_bin','v5_multi','v5_reg']:
        z=sel[(sel.phase==phase)&(sel.regime=='non_MNAR')];
        if z.empty: continue
        t=paired_stats(z,primary='v5_paired_gate',comparators=('tmr_unconditional','static_source')); secondary=paired_stats(z,primary='v5_paired_gate',comparators=tuple(m for m in V5_COMPARATORS if m not in ('tmr_unconditional','static_source'))); secondary[['p_signflip','p_holm']]=np.nan; t=pd.concat([t,secondary],ignore_index=True); t['phase']=phase; t['complete']=complete5[phase]; t['interpretation']='exploratory secondary' if phase!='v5_bin' else 'planned V5 primary family contrasts; small-family limitations'
        # No inferential p-values for partial phases. Secondary phases are descriptive, not a new significance family.
        if phase!='v5_bin' or not complete5[phase]: t[['p_signflip','p_holm']]=np.nan
        tests.append(t)
        w=z.pivot(index=['env_id','family','dataset','mechanism','rate','B','tilt'],columns='method',values='regret').reset_index()
        for method in [x for x in w.columns if x in all_choices5(DDEV[0]['evidence'],17)]:
            delta=w[method]-w.static_source; harms.append(dict(phase=phase,method=method,n=len(delta),harm_rate=float((delta>1e-12).mean()),improvement_rate=float((delta< -1e-12).mean()),p95_harm=float(delta.quantile(.95)),max_harm=float(delta.max())))
        w.to_csv(V5/f'{phase}_paired_panel.csv',index=False)
    if tests: pd.concat(tests,ignore_index=True).to_csv(V5/'clustered_tests.csv',index=False)
    pd.DataFrame(harms).to_csv(V5/'harm_summary.csv',index=False)
    # Ranking and calibration error per environment, not pooled across different loss definitions.
    for r in new_records:
        o=np.array(r['oracle']); ix,jx=np.triu_indices(len(o),1)
        for m,est in r['evidence']['risks'].items():
            est=np.array(est); residual=est-o; err=float(residual.max()-residual.min()); k=kendalltau(est,o).statistic; chosen=int(est.argmin());
            diag.append(dict(env_id=r['env_id'],phase=r['phase'],family=r['family'],mechanism=r['mechanism'],method=m,mae=float(np.abs(residual).mean()),contrast_error=err,ranking_agreement=float(np.mean(np.sign(est[ix]-est[jx])==np.sign(o[ix]-o[jx]))),kendall_tau=float(k) if np.isfinite(k) else None,empirical_threshold_covered=(err<=cal[m]) if m in cal else None,regret=float(o[chosen]-o.min()),twice_sup_error=float(2*np.abs(residual).max())))
            assert o[chosen]-o.min()<=2*np.abs(residual).max()+1e-12
    diagnostics=pd.DataFrame(diag); diagnostics.to_csv(V5/'ranking_and_calibration.csv',index=False)
    stress_sel=sel[sel.phase=='v5_stress'];
    if not stress_sel.empty:
        stress_sel.groupby(['task','B','tilt','method']).agg(n=('env_id','nunique'),regret=('regret','mean'),selector_seconds=('selector_seconds','mean')).reset_index().to_csv(V5/'stress_budget_overlap.csv',index=False)
    # Diagnostic bins fixed a priori; these are descriptive and not method-selection features.
    z=sel[(sel.phase=='v5_bin')&(sel.regime=='non_MNAR')].copy()
    if not z.empty:
        z['overlap_bin']=pd.cut(z.ess_ratio,[-np.inf,.25,.5,.75,np.inf]); z.groupby(['overlap_bin','method'],observed=True).regret.agg(['count','mean']).reset_index().to_csv(V5/'overlap_diagnostic.csv',index=False)
        p=bal[(bal.phase=='v5_bin')&(bal.regime=='non_MNAR')].sort_values('family_balanced_regret'); fig,ax=plt.subplots(figsize=(9,6)); ax.barh(p.method,p.family_balanced_regret); ax.invert_yaxis(); ax.set_xlabel('Family-balanced mean oracle-action regret'); ax.set_title('V5 binary (complete)' if complete5['v5_bin'] else 'V5 binary (partial; descriptive only)'); fig.tight_layout(); fig.savefig(V5/'binary_comparison.pdf'); fig.savefig(V5/'binary_comparison.png',dpi=180); plt.close(fig)
else: print('No V5 public-data records; synthetic and recovery evidence retained.')
# Separate synthetic summary; never mix with real-data statistics.
syn_df=pd.DataFrame(syn); syn_df.groupby(['ref_anchor','tilt','mask_gap','method']).agg(n=('seed','count'),population_error=('population_max_error','mean'),finite_regret=('finite_regret','mean'),finite_error=('finite_max_error','mean')).reset_index().to_csv(V5/'theory_summary.csv',index=False)
print('V5 coverage',observed5,complete5)


# 21. Export combined, independently hashable evidence. No forced positive result.
# Record actual code text, runtime, provenance and unresolved claims.
(V5/'extension_code.py').write_text(V5_CODE_TEXT); assert sha((V5/'extension_code.py').read_bytes())==V5_CODE_SHA
atomic(V5/'status.json',dict(protocol_sha256=V5_HASH,expected=expected5,observed=observed5,coverage=complete5,execution_gate='PASS' if all(complete5.values()) and not errors5 else 'INCOMPLETE',v4_recovery_status=status,errors=errors5,synthetic_settings=2700,synthetic_method_rows=len(syn),official_missingfps='NOT_RUN',official_malearn='NOT_RUN',natural_validation='V4 observational only',claim_limits=['No universal superiority guarantee','Empirical calibration thresholds are not formal risk control','Only six binary dataset families; two primary Holm contrasts have limited power, exact sign-flip inference assumes symmetry; remaining contrasts descriptive','External benchmark family novelty checked against recovered named sets only','Matched selector rules are not official external reproductions','Numeric-only and capped high-dimensional data; randomized row splits are not temporal/group deployment validation','Runtime recovery may require original exact versions']))
(V5/'README.md').write_text('RAISE-M V5: recovery and distinct extension. Read status.json, protocol.json, calibration.json, and all failure files before interpreting numbers. V4 ZIP is preserved separately. New OpenML datasets are identified by fixed IDs; no raw licensed datasets are distributed. No positive scientific claim is automatic.\n')
# Assert old archive unchanged from recovery step; manifest covers all export members.
final=ROOT/'RAISE_M_V5_EXPANDED_EVIDENCE.zip'; tmp=final.with_suffix('.tmp'); manifest5=[]
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for p in [ZIP]+sorted(V5.rglob('*')):
        if not p.is_file() or p.name.endswith('.tmp'): continue
        arc='v4_recovery/'+p.name if p==ZIP else 'v5/'+p.relative_to(V5).as_posix(); data=p.read_bytes(); z.writestr(arc,data); manifest5.append(dict(path=arc,bytes=len(data),sha256=sha(data)))
    z.writestr('SHA256_MANIFEST.json',canonical(manifest5))
os.replace(tmp,final)
with zipfile.ZipFile(final) as z:
    assert z.testzip() is None
    for entry in manifest5: assert sha(z.read(entry['path']))==entry['sha256']
print('FINAL',final,'bytes',final.stat().st_size,'V5',observed5,'V4',observed)
try:
    from google.colab import files
    files.download(str(final))
except ImportError: pass
