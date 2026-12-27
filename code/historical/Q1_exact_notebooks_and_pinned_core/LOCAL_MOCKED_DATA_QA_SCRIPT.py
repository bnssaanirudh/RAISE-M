import os,tempfile,zipfile,io,sys,json,re,traceback,time
from pathlib import Path
import nbformat as nbf
import numpy as np,pandas as pd
from sklearn.datasets import make_classification
P=Path('/mnt/data/RAISE_M_Q1_EXTERNAL_VALIDATION_BATCH_V2_2026-10-25/notebooks')
def run_cell(src,g):
 exec(compile(src,'<notebook_cell>','exec'),g)
with tempfile.TemporaryDirectory(prefix='RAISEM_Q1_TEST_') as temp:
 os.chdir(temp)
 def mock_openml(data_id,as_frame=True,parser='auto'):
  x,y=make_classification(n_samples=360,n_features=8,n_informative=5,n_redundant=1,random_state=int(data_id))
  class Fake:pass
  f=Fake();f.data=pd.DataFrame(x);f.target=pd.Series(y).astype(str)
  return f
 import sklearn.datasets
 sklearn.datasets.fetch_openml=mock_openml
 # Q1-01 run via exec, max one new job
 nb=nbf.read(P/'RAISEM_Q1_01_PROSPECTIVE_324_OPENML.ipynb',as_version=4)
 g={'__name__':'__main__'}
 for i,c in enumerate(nb.cells):
  if c.cell_type!='code' or 'EXPORT' in c.source.upper():continue
  src=c.source.replace('SAVE_TO_DRIVE = True','SAVE_TO_DRIVE = False').replace('MAX_NEW_ENVS_PER_SESSION = 24','MAX_NEW_ENVS_PER_SESSION = 1').replace('AUTO_DOWNLOAD = True','AUTO_DOWNLOAD = False')
  try:run_cell(src,g)
  except Exception as exc:print('Q1-01 FAILED cell',i);traceback.print_exc();raise
 assert g['status']['completed_envs']==1, g['status']
 print('Q1-01 one full-mode environment and 6 mock OpenML dataset fetches: PASS')
 base=Path(temp)/'RAISEM_Q1_EXTERNAL_V2'
 # QA fixture: use actual output's true-action risk rows repeated across 324 *synthetic* env labels, strictly only in temporary QA; all methods have comparable 7 actions
 original_s=pd.read_csv(g['D']/'selection.csv');original_a=pd.read_csv(g['D']/'action_level.csv');original_m=pd.read_csv(g['D']/'mask_metadata.csv')
 S=[];A=[];M=[]
 for i in range(324):
  keys={'dataset':list(g['SOURCE_MANIFEST'])[i//54], 'mechanism':['MCAR','MAR','MAR_FLIP'][i%3], 'rate': [.1,.2,.3][(i//3)%3], 'seed':1000+i}
  s=original_s.copy();a=original_a.copy();m=original_m.copy()
  for j in (s,a,m):
   for k,v in keys.items():j[k]=v
  S.append(s);A.append(a);M.append(m)
 D=g['D'];pd.concat(S,ignore_index=True).to_csv(D/'selection.csv',index=False)
 pd.concat(A,ignore_index=True).to_csv(D/'action_level.csv',index=False)
 pd.concat(M,ignore_index=True).to_csv(D/'mask_metadata.csv',index=False)
 status={'status':'PASS_324_PROSPECTIVE','completed_envs':324};(D/'status.json').write_text(json.dumps(status))
 print('Temporary synthetic schema-only 324 row fixture created; no scientific results taken from it.')
 # Q1-02 all offline cells
 nb=nbf.read(P/'RAISEM_Q1_02_EXTERNAL_SELECTOR_LODO.ipynb',as_version=4)
 g={'__name__':'__main__'}
 for i,c in enumerate(nb.cells):
  if c.cell_type!='code':continue
  src=c.source.replace('SAVE_TO_DRIVE=True','SAVE_TO_DRIVE=False').replace('AUTO_DOWNLOAD=True','AUTO_DOWNLOAD=False')
  try:run_cell(src,g)
  except Exception as exc:print('Q1-02 FAILED cell',i);traceback.print_exc();raise
 assert len(g['result'])==324*12 # 7 original methods + 5 adapted methods
 print('Q1-02 full 6-fold meta benchmark + label perturbation QA + statistics: PASS')
 # Restore one actual matching candidate selector row for matched independent-predictor QA.
 sfix=pd.read_csv(D/'selection.csv')
 m=(sfix.dataset=='credit-g')&(sfix.mechanism=='MCAR')&(sfix.rate==.1)&(sfix.seed==1000)
 assert m.sum()==7
 sfix.loc[m,'seed']=101
 sfix.to_csv(D/'selection.csv',index=False)
 # Q1-03 1 full baseline evaluation with target matching
 nb=nbf.read(P/'RAISEM_Q1_03_CATBOOST_LIGHTGBM_MATCHED_162.ipynb',as_version=4)
 g={'__name__':'__main__'}
 for i,c in enumerate(nb.cells):
  if c.cell_type!='code':continue
  src=c.source.replace('SAVE_TO_DRIVE=True','SAVE_TO_DRIVE=False').replace('MAX_NEW_ENVS_PER_SESSION=24','MAX_NEW_ENVS_PER_SESSION=1').replace('AUTO_DOWNLOAD=True','AUTO_DOWNLOAD=False')
  try:run_cell(src,g)
  except Exception as exc:print('Q1-03 FAILED cell',i);traceback.print_exc();raise
 assert g['status']['complete_envs']==1 and len(g['results'])==3
 print('Q1-03 one matched full CatBoost / LightGBM / TMR environment QA: PASS')
 # Temporary schema fixture for notebook 04 end-to-end (NOT experiment output).
 c0=g['results'].copy(); rr=[]
 for i in range(162):
  r=c0.copy()
  r['dataset']=list(g['DATA'])[i//27]
  r['mechanism']=['MCAR','MAR','MAR_FLIP'][i%3]
  r['rate']=[.1,.2,.3][(i//3)%3]
  r['seed']=2000+i
  rr.append(r)
 pd.concat(rr,ignore_index=True).to_csv(g['D']/'matched_external_predictors.csv',index=False)
 (g['D']/'status.json').write_text(json.dumps({'status':'PASS_162_EXTERNAL_PREDICTORS'}))
 # Execute notebook 04 using synthetic schema-only fixture.
 nb=nbf.read(P/'RAISEM_Q1_04_PAPER_TABLES_AND_FIGURES.ipynb',as_version=4)
 g={'__name__':'__main__'}
 for i,c in enumerate(nb.cells):
  if c.cell_type!='code':continue
  try:run_cell(c.source.replace('SAVE_TO_DRIVE=True','SAVE_TO_DRIVE=False'),g)
  except Exception as exc:print('Q1-04 FAILED cell',i);traceback.print_exc();raise
 assert (g['D']/'fig_selector_regret.png').exists() and (g['D']/'fig_predictor_brier.png').exists()
 print('Q1-04 full manuscript tables + figure export smoke test: PASS')
 print('QA COMPLETE! Temporary synthetic fixtures cleaned automatically.')
