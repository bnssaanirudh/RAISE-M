"""Versioned recovery, not original frozen V4: dataset mirrors & newer CPU stack.
Run with root containing recovered_data/ and original v4/shards, protocol/policy lock."""
import os,sys,pathlib,json,zipfile,hashlib,traceback
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path.append('/usr/lib/python3/dist-packages') # distro requests only, if needed
import numpy as np,pandas as pd,sklearn,scipy
from scipy.io import arff
from threadpoolctl import threadpool_limits
from v4_core import *
root=Path(sys.argv[1]).resolve(); names=sys.argv[2:]; out=Path(__file__).parent
sources={
 'sensorless_drive':(325,'multi','sensorless_drive','Sensorless_drive_diagnosis.txt','csivitu/CSI_ForkThis25_Clustering/Sensorless_drive_diagnosis.txt','9101c388dfa5ccd3bfbec96c00efe2b1d7c36f32','10.24432/C5VP5F'),
 'seeds':(236,'multi','grain_morphology_extension','seeds.zip','Itskindastrange/Seeds-Dataset-UCI/seeds.zip','3f27f1fbcc4a431a1378be058f44344b9ad04894','10.24432/C5H30K'),
 'yacht':(243,'reg','yacht','yacht_hydrodynamics.csv','data-set/yacht-hydrodynamics/yacht_hydrodynamics.csv','ed647bcd61adfb397b01021f5a6cfcdef49b08bb','10.24432/C5XG7R'),
 'climate_crashes':(252,'bin','climate_crashes','climate-model-simulation-crashes.csv','datasets/openml-datasets/data/climate-model-simulation-crashes/climate-model-simulation-crashes.csv','b90fdfd62d8061f730823e1a8fcbeae66880e3a3','10.24432/C5HG71'),
 'qsar_biodeg':(254,'bin','qsar_biodeg','biodeg.csv','NaderNarcisse/QSAR-biodegradation/biodeg.csv','9461163c68f5ac0f6620e5c8addd74cf87f33785','10.24432/C5H60M'),
 'seismic_bumps':(266,'bin','seismic_bumps','seismic-bumps.arff','baiheng2012/mine-ai-platform/data/seismic-bumps.arff','0cbef711eabbfe4199b44611b56b4dd8618546a7','https://archive.ics.uci.edu/dataset/266')}
def read_data(name):
 id,task,family,fn,source,sha1,doi=sources[name]
 path=root/'recovered_data'/fn;b=path.read_bytes();assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==sha1
 if name=='seeds':
    with zipfile.ZipFile(path) as z:
        d=pd.read_csv(z.open('seeds_dataset.txt'),sep=r'\s+',header=None)
    assert d.shape==(210,8);fields=list(d.columns[:-1]);target=7
 elif name=='sensorless_drive':
    d=pd.read_csv(path,sep=r'\s+',header=None);assert d.shape==(58509,49); fields=list(d.columns[:-1]);target=48;assert len(d[target].unique())==11
 elif name=='yacht':
    d=pd.read_csv(path,sep=r'\s+',header=None);assert d.shape==(308,7); fields=list(d.columns[:-1]); target=6
 elif name=='climate_crashes':
    d=pd.read_csv(path);assert d.shape==(540,21);fields=[f'V{i}' for i in range(4,21)];target='Class' # 17 rather than claimed 18 parameters; V1-V3 identifiers excluded
    assert set(d.Class.value_counts())=={46,494}
 elif name=='qsar_biodeg':
    d=pd.read_csv(path,sep=';',header=None);assert d.shape==(1055,42);fields=list(d.columns[:-1]);target=41
 else:
    d=pd.DataFrame(arff.loadarff(path)[0]);assert d.shape==(2584,19);fields=d.select_dtypes('number').columns.tolist();target='class'
 X=d[fields].apply(pd.to_numeric,errors='coerce').to_numpy(float);y=d[target].to_numpy()
 assert np.isfinite(X).all()
 if task!='reg':y=np.searchsorted(np.unique(y.astype(str)),y.astype(str))
 else:y=y.astype(float)
 keep=~pd.DataFrame(X).duplicated().to_numpy();X,y=X[keep],y[keep]
 assert len(y)>=150
 if task!='reg':assert min(np.unique(y,return_counts=True)[1])>=8
 prov=dict(uci_id=id,dataset=name,source=source,git_blob_sha1=sha1,mirror_file_sha256=sha(b),canonical_uci_page=f'https://archive.ics.uci.edu/dataset/{id}',doi_or_url=doi,raw_rows=len(d),deduplicated_rows=len(y),features=[str(x) for x in fields],target=str(target),note='Versioned recovery from non-canonical mirror; official file byte equivalence unverified. Climate uses 17 physical inputs not 18 from UCI description.' if name=='climate_crashes' else 'Versioned recovery from non-canonical mirror; official file byte equivalence unverified.',runtime=dict(python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__))
 return X,y,prov
lock=json.loads((root/'v4/policy_lock.json').read_text()); params=lock['policy']['params']
assert sha(canonical(lock['policy']))==lock['sha256']
records=[]
for f in sorted((root/'v4/shards').glob('development_*.json')):
    z=json.loads(f.read_text());assert sha(canonical(z['records']))==z['sha256'];records.extend(z['records'])
tr=[r for r in records if r['mechanism']!='MNAR']
assert len(tr)==288
# Original record order may differ, so verify membership and tuned parameters.
assert sorted(r['env_id'] for r in tr)==lock['policy']['training_env_ids']
assert list(tune(tr)[0])==params
meta=train_meta(tr)
config=json.loads((root/'v4/protocol_lock.json').read_text())['config'];settings=config['settings']
for name in names:
 try:
    id,task,family,*_=sources[name]; X,y,prov=read_data(name); atomic(out/f'{name}_provenance.json',prov)
    phase={'reg':'regression','multi':'multiclass','bin':'confirmation'}[task]
    seeds=config['confirm_seeds' if task=='bin' else 'ext_seeds']; all_r=[]
    for seed in seeds:
        shard=out/f'{name}_{seed}.json'
        if shard.exists():
            r=json.loads(shard.read_text());assert sha(canonical(r['records']))==r['sha256'];all_r.extend(r['records']);continue
        with threadpool_limits(limits=1):
            ix=split_data(X,y,task,seed,settings['cap'])
            rr=run_split(X,y,task,*ix,seed,settings,params,meta)
        for row in rr:
            row.update(dataset=name,family=family,task=task,phase='recovery_'+phase,seed=seed,env_id=f'recovery_{phase}_{id}_{seed}_{row["mechanism"]}_{row["rate"]}',split_sha256=sha(canonical([x.tolist() for x in ix])))
        atomic(shard,dict(records=rr,sha256=sha(canonical(rr))));all_r.extend(rr)
        print(name,seed,len(all_r),flush=True)
    s,a=record_rows(all_r);s.to_csv(out/f'{name}_selections.csv',index=False);a.to_csv(out/f'{name}_action_risks.csv',index=False)
 except Exception as e:
    print(name,'ERROR',repr(e),traceback.format_exc(),flush=True);atomic(out/f'{name}_error.json',dict(error=repr(e),trace=traceback.format_exc()))
