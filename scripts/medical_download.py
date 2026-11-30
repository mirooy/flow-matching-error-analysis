"""Download only the official pinned OrganAMNIST28 archive and verify its published MD5."""
import hashlib,json,urllib.request
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'data/medical/organamnist.npz';p.parent.mkdir(parents=True,exist_ok=True)
meta=json.loads((ROOT/'experiments/medical/official_metadata.json').read_text())
assert meta['url']=='https://zenodo.org/records/10519652/files/organamnist.npz?download=1'
assert meta['MD5']=='68e3f8846a6bd62f0c9bf841c0d9eacc'
if not p.exists():
 temp=p.with_suffix('.partial');urllib.request.urlretrieve(meta['url'],temp)
 assert hashlib.md5(temp.read_bytes()).hexdigest()==meta['MD5'],'Checksum mismatch; partial file retained'
 temp.replace(p)
assert hashlib.md5(p.read_bytes()).hexdigest()==meta['MD5']
with np.load(p) as a:
 arrays={k:dict(shape=list(a[k].shape),dtype=str(a[k].dtype)) for k in a.files}
 for s,n in meta['n_samples'].items():assert a[s+'_images'].shape==(n,28,28) and a[s+'_labels'].shape==(n,1)
manifest=dict(source=meta['url'],license=meta['license'],md5=meta['MD5'],sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size,arrays=arrays,normalization='float32(uint8)/127.5-1',patient_identifiers_present=False)
(ROOT/'runs/verification').mkdir(parents=True,exist_ok=True)
(ROOT/'runs/verification/dataset_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
