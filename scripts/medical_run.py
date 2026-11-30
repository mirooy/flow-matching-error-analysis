import argparse,json,time,traceback,hashlib,platform
import numpy as np
import torch
from medical_core import *
from cache_integrity import identity,valid_cache,write_receipt
import medical_core as core

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['benchmark','prepare','train','evaluate']);p.add_argument('--config',default=str(ROOT/'configs/medical/cpu_smoke.json'));p.add_argument('--device',default='auto');a=p.parse_args();c=config(a.config);device=select_device(a.device);torch.set_num_threads(c['threads'])
 mode='smoke' if c['smoke'] else 'full';out=ROOT/'runs/medical'/mode;out.mkdir(parents=True,exist_ok=True);data=load_data();cfg_hash=hashlib.sha256(Path(a.config).read_bytes()).hexdigest()
 if not c['smoke'] and device.type=='cpu' and a.stage in ['benchmark','train']:raise RuntimeError('Full experiment requires CUDA or MPS. Use smoke config for CPU.')
 ledgerpath=out/'compute_ledger.json';ledger=json.loads(ledgerpath.read_text()) if ledgerpath.exists() else []
 limit=1800 if c['smoke'] else c['remaining_gpu_hours']*3600
 remaining=limit-sum(x['seconds'] for x in ledger);assert remaining>0,'Compute budget exhausted'
 start=time.perf_counter();core.DEADLINE=start+remaining;status='failed'
 try:
  if a.stage=='benchmark':
   torch.manual_seed(900);g=torch.Generator().manual_seed(901);net=UNet(c['width']).to(device);opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
   for _ in range(2):train_step(net,opt,data['train'],c,g,device)
   sync(device);t0=time.perf_counter()
   losses=[train_step(net,opt,data['train'],c,g,device) for _ in range(c['benchmark_steps'])];sync(device);stepsec=(time.perf_counter()-t0)/c['benchmark_steps']
   evaldevice=torch.device('cpu') if device.type=='mps' else device
   nb=min(c.get('benchmark_eval_samples',1),c['n_eval']);assert nb>0
   z=torch.randn(nb,1,28,28,generator=g,dtype=torch.float64)*np.sqrt(c['source_variance']);t0=time.perf_counter();_,ref,_=run_eval(net,c,z,data['val'][:nb],evaldevice);evalbatch=time.perf_counter()-t0;evalone=evalbatch/nb
   estimated=c['time_safety_factor']*(len(c['seeds'])*max(c['checkpoints'])*stepsec+len(c['seeds'])*len(c['checkpoints'])*len(c['eval_splits'])*c['n_eval']*evalone)
   b=dict(config_sha256=cfg_hash,device=str(device),platform=platform.platform(),torch=torch.__version__,cuda_available=torch.cuda.is_available(),mps_available=torch.backends.mps.is_available(),parameters=sum(p.numel() for p in net.parameters()),train_step_seconds=stepsec,evaluate_one_image_seconds=evalone,benchmark_eval_samples=nb,evaluate_batch_seconds=evalbatch,reference=ref,estimated_full_job_seconds=estimated,budget_seconds=limit,feasible=estimated+time.perf_counter()-start<remaining,loss_first=losses[0],loss_last=losses[-1],cuda_peak_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None)
   (out/'benchmark.json').write_text(json.dumps(b,indent=2));print(json.dumps(b,indent=2),flush=True)
  elif a.stage=='prepare':
   bench=json.loads((out/'benchmark.json').read_text());assert bench['config_sha256']==cfg_hash and bench['feasible'],'Runtime benchmark must pass before freezing'
   u=dirs(c);rng=np.random.default_rng(74000);floors={};n=c['n_eval'];v=data['val'];repeats={}
   for space in ['pixel','feature']:
    vals=[]
    for _ in range(12):
     idx=rng.choice(len(v),size=2*n,replace=False);x=reprs(v[idx[:n]].double())[space];y=reprs(v[idx[n:]].double())[space];d=decompose(x,x,y,u[space]);vals.append(d['total_error_squared']**.5)
    repeats[space]=vals;floors[space]=.05*float(np.median(vals))
   assert n*len(c['eval_splits']) <= len(data['test'])
   perm=np.random.default_rng(c['target_seed']).permutation(len(data['test']))
   indices={str(s):perm[i*n:(i+1)*n].tolist() for i,s in enumerate(c['eval_splits'])}
   freeze=dict(config=c,config_sha256=cfg_hash,validation_sw2_replicates=repeats,absolute_floors=floors,test_indices=indices,overlap={f'{s}_{t}':len(set(indices[str(s)])&set(indices[str(t)])) for s in c['eval_splits'] for t in c['eval_splits'] if s<t})
   path=out/'frozen_protocol.json'
   if path.exists():assert json.loads(path.read_text())==freeze,'Frozen protocol cannot be changed'
   else:path.write_text(json.dumps(freeze,indent=2))
   print('Frozen validation thresholds and evaluation indices',flush=True)
  elif a.stage=='train':
   b=json.loads((out/'benchmark.json').read_text());assert b['config_sha256']==cfg_hash and b['device']==str(device) and b['feasible'],'Benchmark gate failed'
   freeze=json.loads((out/'frozen_protocol.json').read_text());assert freeze['config_sha256']==cfg_hash
   for seed in c['seeds']:
    torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+1000);net=UNet(c['width']).to(device);opt=torch.optim.AdamW(net.parameters(),lr=c['lr'],weight_decay=c['weight_decay']);base=out/f'seed{seed}';base.mkdir(parents=True,exist_ok=True);begin=0;trace=[]
    existing=[s for s in c['checkpoints'] if (base/f'{s}.pt').exists()]
    if existing:
     begin=max(existing);saved=torch.load(base/f'{begin}.pt',map_location=device,weights_only=False);assert saved['config_sha256']==cfg_hash and saved['seed']==seed and saved['step']==begin;assert all((base/f'{s}.pt').exists() for s in c['checkpoints'] if s<=begin),'Missing earlier checkpoint';net.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);g.set_state(saved['rng'].cpu());trace=saved['trace']
    for step in range(begin+1,max(c['checkpoints'])+1):
     core.check_deadline();loss=train_step(net,opt,data['train'],c,g,device);trace.append(dict(step=step,loss=loss))
     if step in c['checkpoints']:
      torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),rng=g.get_state(),step=step,seed=seed,trace=trace,config_sha256=cfg_hash),base/f'{step}.pt');save_csv(base/'training.csv',trace);print('checkpoint',seed,step,loss,flush=True)
  elif a.stage=='evaluate':
   freeze=json.loads((out/'frozen_protocol.json').read_text());assert freeze['config_sha256']==cfg_hash
   # Same precision/device for low/reference endpoint comparisons. MPS requires CPU float64 evaluation.
   evaldevice=torch.device('cpu') if device.type=='mps' else device
   for seed in c['seeds']:
    for step in c['checkpoints']:
     saved=torch.load(out/f'seed{seed}/{step}.pt',map_location='cpu',weights_only=False);assert saved['config_sha256']==cfg_hash and saved['seed']==seed and saved['step']==step
     net=UNet(c['width']);net.load_state_dict(saved['model'])
     for split in c['eval_splits']:
      core.check_deadline();dest=out/f'eval_{seed}_{step}_{split}';dest.mkdir(parents=True,exist_ok=True)
      expected=identity(a.config,out/f'seed{seed}/{step}.pt',dict(seed=seed,step=step,split=split,frozen_sha256=hashlib.sha256((out/'frozen_protocol.json').read_bytes()).hexdigest(),device=str(evaldevice)))
      required=['complete.json','metrics.csv','endpoints.npz']
      if valid_cache(dest,expected,required):continue
      g=torch.Generator().manual_seed(c['source_seed']+split);z=torch.randn(c['n_eval'],1,28,28,generator=g,dtype=torch.float64)*np.sqrt(c['source_variance']);target=data['test'][freeze['test_indices'][str(split)]]
      rows,info,end=run_eval(net,c,z,target,evaldevice)
      for r in rows:r.update(seed=seed,step=step,split=split,samples=c['n_eval'],smoke=c['smoke'])
      save_csv(dest/'metrics.csv',rows);np.savez_compressed(dest/'endpoints.npz',**end);(dest/'complete.json').write_text(json.dumps(dict(seed=seed,step=step,split=split,config_sha256=cfg_hash,reference=info,evaluation_device=str(evaldevice)),indent=2));write_receipt(dest,expected,required);print('evaluated',seed,step,split,flush=True)
  status='complete'
 except Exception:
  with (out/'failures.log').open('a') as f:f.write(time.strftime('%Y-%m-%d %H:%M:%S')+' '+a.stage+'\n'+traceback.format_exc()+'\n')
  raise
 finally:
  ledger.append(dict(stage=a.stage,status=status,device=str(device),seconds=time.perf_counter()-start,config_sha256=cfg_hash));ledgerpath.write_text(json.dumps(ledger,indent=2))
if __name__=='__main__':main()
