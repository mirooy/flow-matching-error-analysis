"""Run explicit experiment stages; --dry-run validates commands without training."""
import argparse,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('workflow',choices=['baseline','synthetic','robustness','medical']);p.add_argument('--dry-run',action='store_true');p.add_argument('--device',choices=['cuda','cpu','mps'],default='cuda');a=p.parse_args()
python=sys.executable
jobs={
 'baseline':[['baseline_train.py','--config','configs/reproduction/cpu.json'],['baseline_evaluate.py','--config','configs/reproduction/cpu.json'],['baseline_timewarp.py','--config','configs/reproduction/cpu.json'],['baseline_analyze.py','--config','configs/reproduction/cpu.json'],['baseline_condition_analysis.py','--config','configs/reproduction/cpu.json'],['baseline_scale_sensitivity.py','--config','configs/reproduction/cpu.json']],
 'synthetic':[['regularization_run.py','train'],['regularization_run.py','validation'],['regularization_analyze.py','--select'],['regularization_run.py','test'],['regularization_analyze.py']],
 'robustness':[['robustness_run.py','train'],['robustness_run.py','evaluate'],['robustness_analyze.py'],['robustness_field_error.py'],['robustness_extended_analysis.py'],['robustness_figures.py']],
 'medical':[['medical_run.py',stage,'--config','configs/medical/gpu.json','--device',a.device] for stage in ['benchmark','prepare','train','evaluate']]+[['medical_analyze.py','--mode','full']]
}
env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(ROOT/'runs/matplotlib'))
for group in ['baseline','regularization','robustness','medical']:
 for parent in ['experiments','runs/figures','runs/reports']:(ROOT/parent/group).mkdir(parents=True,exist_ok=True)
for job in jobs[a.workflow]:
 assert (ROOT/'scripts'/job[0]).is_file()
 for i,arg in enumerate(job):
  if arg=='--config':assert (ROOT/job[i+1]).is_file()
 cmd=[python,str(ROOT/'scripts'/job[0]),*job[1:]]
 print(' '.join(['python','scripts/'+job[0],*job[1:]]),flush=True)
 if not a.dry_run:subprocess.run(cmd,cwd=ROOT,env=env,check=True)
