"""Versioned mirror-based V5 extension. Original V5 remains incomplete."""
import sys,os,json,hashlib,pathlib,traceback
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path.append('/usr/lib/python3/dist-packages')
from v4_core import *
import sklearn,scipy
root=Path(sys.argv[1]).resolve(); VS=Path(__file__).parent; cfg5=json.loads((VS/'original_protocol.json').read_text())['config']
# Extract exact upstream selector/preparation/evaluation functions, not historical acquisition or environment guards.
src=(VS/'original_extension_code.py').read_text()
cal=cfg5['calibration'];NEW_SETTINGS=cfg5['settings'];V5_HASH='V5-20261222-mirror-runtime-v1'
records=[]
for f in sorted((root/'v4/shards').glob('development_*.json')):
 z=json.loads(f.read_text()); assert sha(canonical(z['records']))==z['sha256'];records+=z['records']
DDEV=[r for r in records if r['mechanism']!='MNAR'];lock=json.loads((root/'v4/policy_lock.json').read_text());params=lock['policy']['params']
assert sorted(r['env_id'] for r in DDEV)==lock['policy']['training_env_ids']
assert list(tune(DDEV)[0])==params
meta=train_meta(DDEV)
exec(src[src.index('def v5_choices('):src.index('# Validate selector invariance')])
exec(src[src.index('def prep5('):src.index('def run5(')])
STRESS_MECH=cfg5['stress']['mech'];STRESS_RATE=cfg5['stress']['rate'];STRESS_B=cfg5['stress']['B'];STRESS_TILT=cfg5['stress']['tilt']
seeds=cfg5['seeds']; hashes={'churn':'ce65027c921a824c17e2bff1c8505e7b5190b038','superconduct':'640ab7324838686593e5f85021c3e67b43d257b8','elevators':'fc1c0d4d7b2632556e53e5c678ef0e6d9a9e7d47','madelon':'2ded4dfe184feaea8e89eb63ee177aee1a7afb3f','Bioresponse':'87948c41ce5a2279d0a70452556ef885dc0d127f','steel-plates-fault':'cf6aeb29957cf12e2faf0a8e5e8b3bc51494ddfa','satimage':'1a07618616db583d856403eb4a8254b37d71f801','credit-approval':'a97dbda3c658b451f87fdddc9cb6222d83fb130a','vehicle':'9518147e5f4b0dfe6f7449ea3490eb2d13012cc5','sick':'da90856446f11da0933aefd4bd2f6c732e875caa','letter':'b8a50a057482b4b14065b352cc4b769f26c680c0'}
for name in sys.argv[2:]:
 try:
    spec=next(s for s in cfg5['datasets'] if s[1]==name);id,_,task,family=spec
    source=f'https://github.com/datasets/openml-datasets/tree/main/data/{name}'
    if name in ['cpu-act','sulfur']:
        nm='computer' if name=='cpu-act' else 'sulfur'
        source=f'https://github.com/Unco3892/clear/tree/main/data/data_{nm}'
        paths=[root/'recovered_data'/f'v5_{nm}_{f}.csv' for f in ['X','y']]
        blobs=[p.read_bytes() for p in paths]
        shas=[hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest() for b in blobs]
        expected={'cpu-act':['b62f95e4e8a0df294523199f420515f497b67bd7','d12415763673e4fadde722be3db996146e690257'],'sulfur':['b68619bb562c9dcc08fb00c974b4f66e852a9623','8eecea74510441080c6d8fcbe8af4627cec37f9e']}
        assert shas==expected[name]
        d=pd.read_csv(io.BytesIO(blobs[0])); yy=pd.read_csv(io.BytesIO(blobs[1]),header=None)
        assert d.shape==((8192,21) if name=='cpu-act' else (10081,5)) and len(yy)==len(d)
        target='outcome';d[target]=yy.iloc[:,0];raw=b''.join(blobs);gitsha='|'.join(shas)
    elif name=='wilt':
        paths=[root/'recovered_data'/f'wilt_{f}.csv' for f in ('training','testing')]
        source='https://github.com/anushamanur/Wilt'
        blobs=[p.read_bytes() for p in paths]; shas=[hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest() for b in blobs]
        assert shas==['e2fc28b0d44e8121fbebf19d4ae5b6d374135f79','b206e2128bcc20741b157c928d92e731c8f887ef']
        d=pd.concat([pd.read_csv(io.BytesIO(b),header=None) for b in blobs],ignore_index=True)
        assert len(d)==4839; d.columns=['class','GLCM_Pan','Mean_G','Mean_R','Mean_NIR','SD_Pan'];target='class'; raw=b''.join(blobs); gitsha='|'.join(shas)
    else:
        raw=(root/'recovered_data'/ (f'v5_{name}.arff' if name=='elevators' else f'v5_{name}.csv')).read_bytes()
        gitsha=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
        # Reconstruct CRLF if original file used carriage returns; do not silently accept mismatching bytes.
        if gitsha!=hashes[name]:
            rb=raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
            if hashlib.sha1(f'blob {len(rb)}\0'.encode()+rb).hexdigest()==hashes[name]:raw=rb;gitsha=hashes[name]
        assert gitsha==hashes[name],(gitsha,hashes[name])
        if name=='elevators':
            from scipy.io import arff
            source='https://github.com/renatopp/arff-datasets/blob/master/regression/elevators.arff'
            d=pd.DataFrame(arff.loadarff(io.StringIO(raw.decode()))[0]);assert d.shape==(16599,19)
        else: d=pd.read_csv(io.BytesIO(raw),na_values=['?','NA'])
        target=d.columns[-1]
    if name=='churn':
        source='https://github.com/PatrickJWalsh/Customer-Churn/blob/main/churn.csv';assert len(d)==5000;target='churn'
    if name=='superconduct':
        source='https://github.com/saranggalada/ML_Superconductivity/blob/master/superconduct/train.csv';assert d.shape==(21263,82)
    if name=='steel-plates-fault':
        source='https://github.com/iamMPAI/Steel-plates-faults/blob/main/stell-faults.csv'
        assert d.shape==(1941,34)
        onehot=d.iloc[:,-7:]; assert (onehot.sum(axis=1)==1).all()
        target='reconstructed_7_class';d[target]=onehot.idxmax(axis=1);d=d.drop(columns=onehot.columns)
    fields=d.drop(columns=[target]).select_dtypes('number').columns.tolist()
    fields=[c for c in fields if str(c).replace(' ','').lower() not in {'id','rowid','sampleid','patientid','phone','phonenumber','class','target','label','outcome','churn','fault','faulttype','pastry','zscratch','kscratch','stains','dirtiness','bumps','otherfaults'} and not str(c).lower().startswith('unnamed')]
    if len(fields)>128: fields=[fields[i] for i in sorted(rng(seeded('v5features',id)).choice(len(fields),128,replace=False))]
    X=d[fields].to_numpy(float);t=d[target];assert t.notna().all()
    if task=='reg':y=t.to_numpy(float);labels=[]
    else:labels=sorted(set(t.astype(str)));y=np.searchsorted(labels,t.astype(str))
    keep=~pd.DataFrame(X).duplicated().to_numpy();X,y=X[keep],y[keep]
    if task!='reg':assert np.unique(y,return_counts=True)[1].min()>=15
    array_sha=sha(np.ascontiguousarray(X,dtype='<f8').tobytes()+np.ascontiguousarray(y,dtype='<f8').tobytes())
    pv=dict(spec=spec,source=source,git_sha1=gitsha,mirror_sha256=sha(raw),array_sha256=array_sha,n=len(y),raw_n=len(d),features=fields,labels=labels,target=target,source_id_unverified=True,runtime=dict(python=sys.version,numpy=np.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,pandas=pd.__version__))
    atomic(VS/f'{name}_provenance.json',pv)
    rr=[]
    for seed in seeds[task]:
        rr+=experiment5(spec,seed,X,y,pv,False);print(name,'main',seed,len(rr),flush=True)
    main=len(rr)
    if id in cfg5['stress']['ids']:
        for seed in cfg5['stress']['seeds']:
            rr+=experiment5(spec,seed,X,y,pv,True);print(name,'stress',seed,len(rr)-main,flush=True)
    s,a=record_rows(rr);s.to_csv(VS/f'{name}_selections.csv',index=False);a.to_csv(VS/f'{name}_action_risks.csv',index=False)
 except Exception as e:
    traceback.print_exc();atomic(VS/f'{name}_error.json',dict(error=repr(e),trace=traceback.format_exc()))
