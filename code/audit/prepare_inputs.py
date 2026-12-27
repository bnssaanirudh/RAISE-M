"""Materialize only the archived CSVs needed for the CPU audit. No data downloads."""
from pathlib import Path
import zipfile,io,sys,shutil
src,out=map(Path,sys.argv[1:3]);out.mkdir(parents=True,exist_ok=True)
for f in src.glob('Q1_0[123]*RESULTS.zip'): shutil.copyfile(f,out/f.name)
with zipfile.ZipFile(src/'RAISE_M_V4_COMPLETE_EVIDENCE.zip') as z:
    for member,new in [('historical_frozen.zip','historical_frozen.zip'),('all_selections.csv','v4_all_selections.csv'),('all_action_risks.csv','v4_all_action_risks.csv'),('status.json','v4_status.json')]:
        (out/new).write_bytes(z.read(member))
with zipfile.ZipFile(src/'RAISE_M_V5_CPU_PARTIAL_EVIDENCE.zip') as z:
    with zipfile.ZipFile(io.BytesIO(z.read('RAISE_M_V5_EXPANDED_EVIDENCE.zip'))) as inner:
        (out/'v5_theory_simulation.csv').write_bytes(inner.read('v5/theory_simulation.csv'))
