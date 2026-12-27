"""Restore compressed CSV evidence with SHA-256 verification; never overwrite different bytes."""
from pathlib import Path
import gzip, hashlib, json
p=Path(__file__).resolve().parent
for name,v in json.loads((p/'compressed_results.json').read_text()).items():
    x=gzip.decompress((p/v['gzip']).read_bytes())
    assert len(x)==v['bytes'] and hashlib.sha256(x).hexdigest()==v['sha256']
    f=p/name
    if f.exists():
        assert f.read_bytes()==x, f'Conflicting existing file: {name}'
    else:
        f.parent.mkdir(parents=True,exist_ok=True); f.write_bytes(x)
    print(name)
