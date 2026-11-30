import argparse,json,time
from pathlib import Path
from fmdynamics.synthetic import train,config_hash
p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--benchmark',action='store_true');args=p.parse_args()
c=json.loads(Path(args.config).read_text());root=Path(__file__).resolve().parents[1];out=root/c['output']
if args.benchmark:
    records=[]
    for method in ['independent','ot']:
        for rep in range(3):
            _,r=train(c,'gmm',900+rep,method,None,steps=100);records.append(r);print(json.dumps(r),flush=True)
    (root/'experiments/baseline/benchmark.json').write_text(json.dumps({'config_hash':config_hash(c),'runs':records},indent=2))
else:
    out.mkdir(parents=True,exist_ok=True)
    locked=out/'config.json'
    if locked.exists():assert json.loads(locked.read_text())==c,'Config changed in existing run directory'
    else:locked.write_text(json.dumps(c,indent=2))
    for name in c['datasets']:
        for seed in c['seeds']:
            for method in ['independent','ot']:
                dest=out/f'{name}_{seed}_{method}'
                if dest.exists():
                    assert (dest/'training.json').exists(),'Incomplete run; inspect before restarting'
                    print('Already complete:',dest.name,flush=True);continue
                _,r=train(c,name,seed,method,dest)
                print(json.dumps(r),flush=True)
