"""Rebuild finalized manuscript vector plots from compact recorded data."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
subprocess.run([sys.executable,str(ROOT/'scripts/submission_figures.py'),'--output',str(ROOT/'runs/figures/publication')],check=True)
