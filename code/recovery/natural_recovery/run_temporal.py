"""Additional observational station-quarter study. No target mask injection.
New sites chosen by name before fitting. Not causal or live deployment."""
import os,sys
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
sys.path.append('/usr/lib/python3/dist-packages')
from v4_core import *
import sklearn,scipy
root=Path(sys.argv[1]).resolve();out=Path(__file__).parent
lock=json.loads((root/'v4/policy_lock.json').read_text());params=lock['policy']['params'];rr=[]
for p in sorted((root/'v4/shards').glob('development_*.json')):
 x=json.loads(p.read_text()); assert sha(canonical(x['records']))==x['sha256'];rr+=x['records']
tr=[r for r in rr if r['mechanism']!='MNAR']
assert sorted(r['env_id'] for r in tr)==lock['policy']['training_env_ids']
assert list(tune(tr)[0])==params
meta=train_meta(tr)
shas={'Dongsi':'6572efa02df40c49fbda948361884c27665dd32f','Guanyuan':'258cc59dd718afcc40b28893543cf481c0bf892c','Tiantan':'2dadff7aa1734134b9ad638162db0b7a5d81b571'}
for station in sys.argv[2:]:
    fn=f'PRSA_Data_{station}_20130301-20170228.csv';p=root/'recovered_data'/fn;b=p.read_bytes();assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==shas[station]
    d=pd.read_csv(p,na_values=['NA']);assert len(d)==35064 and set(d.station)=={station}
    dt=pd.to_datetime(d[['year','month','day','hour']]);order=np.argsort(dt.to_numpy());d=d.iloc[order].reset_index(drop=True);dt=dt.iloc[order].reset_index(drop=True)
    fields=['TEMP','PRES','DEWP','RAIN','WSPM'];y=d['PM2.5'].to_numpy(float);X=d[fields].to_numpy(float);keep=np.isfinite(y);X,y,dt=X[keep],y[keep],dt[keep].reset_index(drop=True)
    prov=dict(dataset=station,uci='https://archive.ics.uci.edu/dataset/501',source=f'https://github.com/fearlab/Datasets/blob/master/{fn}',blob_sha1=shas[station],sha256=sha(b),target='PM2.5',features=fields,rows_before=len(d),rows_with_observed_target=len(y),native_missing=float(np.isnan(X).mean()),runtime=dict(python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__))
    atomic(out/f'{station}_provenance.json',prov)
    all_r=[]
    for quarter,tr,ref,tgt in natural_splits(X,y,dt):
        seed=seeded(station,quarter)
        with threadpool_limits(limits=1):
            rows=run_split(X,y,'reg',tr,ref,tgt,seed,{'B':5,'scenarios':[('NATURAL',0.)]},params,meta,True)
        for row in rows:
            row.update(dataset=station,family='beijing_air_quality',task='reg',phase='natural_recovery',seed=seed,env_id=f'natural_recovery_{station}_{quarter}',quarter=quarter,split_sha256=sha(canonical([i.tolist() for i in (tr,ref,tgt)])))
        atomic(out/f'{station}_{quarter}.json',dict(records=rows,sha256=sha(canonical(rows))));all_r+=rows
        print(station,quarter,flush=True)
    s,a=record_rows(all_r);s.to_csv(out/f'{station}_selections.csv',index=False);a.to_csv(out/f'{station}_action_risks.csv',index=False)
