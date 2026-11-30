"""Fail-closed cache provenance. Historical completions require manual audit, not silent reuse."""
import hashlib,json
from pathlib import Path
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def identity(config,checkpoint,metadata):
 root=Path(__file__).resolve().parents[1]
 return {'config_sha256':digest(config),'checkpoint_sha256':digest(checkpoint),'metadata':metadata,
         'code_sha256':{str(p.relative_to(root)):digest(p) for base in [root/'scripts',root/'src'] for p in sorted(base.rglob('*.py'))}}
def write_receipt(dest,expected,required):
 dest=Path(dest)
 receipt={'identity':expected,'files':{name:digest(dest/name) for name in required}}
 (dest/'cache_integrity.json').write_text(json.dumps(receipt,indent=2))
def valid_cache(dest,expected,required):
 dest=Path(dest)
 if not (dest/'complete.json').exists():return False
 p=dest/'cache_integrity.json'
 if not p.exists():raise RuntimeError('Historical cache lacks provenance receipt; use a fresh result directory after audit')
 receipt=json.loads(p.read_text())
 if receipt['identity']!=expected:raise RuntimeError('Cache identity mismatch')
 for name in required:
  if not (dest/name).is_file() or receipt['files'].get(name)!=digest(dest/name):raise RuntimeError('Missing or altered cached output: '+name)
 return True
