"""Check imports, configuration routing, source-result hashes and staged-file hygiene."""
import ast,hashlib,importlib,importlib.util,json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
def main():
 missing=[]
 for p in [*(ROOT/'src').rglob('*.py'),*(ROOT/'scripts').glob('*.py'),*(ROOT/'tests').glob('*.py')]:
  tree=ast.parse(p.read_text(),filename=str(p))
  for node in ast.walk(tree):
   mods=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and node.level==0 else []
   for mod in mods:
    if mod and importlib.util.find_spec(mod) is None:missing.append((p.name,mod))
 assert not missing,missing
 for mod in ['fmdynamics.core','fmdynamics.synthetic','baseline_evaluate','regularization_train','regularization_evaluate','robustness_common','robustness_evaluate','medical_model','medical_core','medical_diagnostics','cache_integrity']:importlib.import_module(mod)
 for p in (ROOT/'configs').rglob('*.json'):
  config=json.loads(p.read_text())
  if isinstance(config,dict) and 'output' in config:assert config['output'].startswith('runs/')
 for name in ['baseline','synthetic','robustness','medical']:
  subprocess.run([sys.executable,str(ROOT/'scripts/workflow.py'),name,'--dry-run'],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
 jobs=json.loads((ROOT/'configs/synthetic/robustness/evaluations.json').read_text())
 tasks=json.loads((ROOT/'configs/synthetic/robustness/tasks.json').read_text());taskids={t['id'] for t in tasks}
 for job in jobs:
  assert job['checkpoint'].startswith('runs/')
  parts=Path(job['checkpoint']).parts
  if parts[1]=='robustness':assert parts[3] in taskids
 entries=json.loads((ROOT/'docs/artifact_mapping.json').read_text())
 for e in entries:
  p=ROOT/e['release'];assert p.exists(),str(p)
  assert hashlib.sha256(p.read_bytes()).hexdigest()==e['release_sha256'],str(p)
  if e['release'].startswith('results/'):assert e['source_sha256']==e['release_sha256']
 assert (ROOT/'README.md').exists()
 # Inspect the index when available, otherwise the intended release tree.
 q=subprocess.run(['git','ls-files','--cached','-z'],cwd=ROOT,capture_output=True)
 names=q.stdout.decode().split('\0') if q.returncode==0 and q.stdout else [str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file() and not any(x in p.parts for x in ['runs','data','.git','__pycache__']) and not any(x.endswith('.egg-info') for x in p.parts)]
 names=[n for n in names if n];problems=[];size=0
 secret=re.compile(r'gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{30,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----|AKIA[A-Z0-9]{16}')
 for name in names:
  p=ROOT/name;size+=p.stat().st_size
  if p.is_symlink() or p.stat().st_size>8_000_000 or p.suffix in ['.npz','.npy','.pt','.pth','.ckpt','.log','.aux']:problems.append(name)
  if p.suffix not in ['.pdf','.png']:
   text=p.read_text()
   if secret.search(text) or re.search(r'/(?:home|Users)/[A-Za-z0-9_.-]+/',text):problems.append(name)
 assert not problems,problems
 print(json.dumps({'imports':'pass','configuration_routes':'pass','mapped_artifacts':len(entries),'staged_or_release_files':len(names),'release_bytes':size,'sensitive_file_scan':'no matches in checked patterns','recorded_result_hashes':'unchanged'},indent=2))
if __name__=='__main__':main()
