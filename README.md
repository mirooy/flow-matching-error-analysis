# Flow Matching Error Analysis

A theoretical and empirical study of numerical integration and distributional errors in Flow Matching.

## Research overview

A more accurate ODE solver follows a learned flow more faithfully. That does not necessarily make its generated distribution closer to the data: numerical bias can partially compensate for an imperfect learned field. This repository separates those two errors through mathematical controls, synthetic experiments and a small medical-image study.

## Central research question

**Can we improve numerical integration accuracy without compromising distribution learning quality?**

We compare a low-NFE solution to a converged reference of the **same field**, and separately compare each generated distribution to the target. Regularization changes the field itself and is analyzed separately from solver refinement.

## Key theoretical finding

For a Gaussian translation with time-dependent velocity `v(t,x)=c+kt`, Euler endpoint RMSE decreases as `k/(2N)`, whereas target Wasserstein distance increases as `k(1−1/N)/2`. Better integration therefore does not guarantee better distributional accuracy.

For fixed empirical projections, the exact identity `T=M+D+C` separates reference discrepancy, discretization discrepancy and their signed interaction. Less favorable cancellation can outweigh a reduction in discretization error. These are squared **sliced** Wasserstein terms, not interchangeable with full-dimensional Wasserstein distance. See [derivations and assumptions](docs/THEORY.md).

## Main research figure

![Medical numerical and distributional disagreement](figures/medical_main.png)

A retrospectively selected learned field (seed 42, 15k updates, Heun NFE 8→16) shows lower endpoint RMSE but higher pixel sliced Wasserstein distance in three evaluation subsets. Across all 54 prespecified contrasts per representation, five pixel-space and seven pooling-feature cases qualify; all occur at 15k. Only one model–solver contrast persists across all three subsets. Subsets and checkpoints are dependent. This is limited empirical support for a theoretical non-guarantee, not a universal failure of accurate solvers or a clinical finding.

## Experimental overview

| Study | Design | Scope |
|---|---|---|
| Mathematical controls | Gaussian fields, derivative checks, Euler/Heun, quantile identity | Exact and numerical controls |
| Baseline reproduction | GMM / Two Moons; Independent / minibatch OT; seeds 42–44 | Adapted Tong et al. Table 2 subset, not exact reproduction |
| Regularization | 2 couplings × 5 strengths × 2 datasets × 3 seeds | Validation selection; separate held-out evaluation |
| Robustness | Fresh subsets, training budgets, batch, width and target regimes | Failure cases and within-/between-model diagnostics |
| Medical | OrganAMNIST28, Independent-CFM U-Net; 3 seeds × 3 checkpoints × 3 subsets | Low-resolution distributional evaluation; no clinical validation |

The reproduced NPE ordering favors OT, but the Moons OT magnitude differs from the paper. Acceleration regularization is not claimed as a new method. Numerical improvement can coexist with worse reference or low-NFE target fit. All recorded CSVs are retained byte-for-byte; new outputs go to `runs/`.

## Repository structure

```text
src/fmdynamics/       Shared field, coupling, solver and metric operations
configs/reproduction/  Baseline and lightweight CPU configurations
configs/synthetic/   Regularization and robustness manifests
configs/medical/     U-Net experiment and CPU smoke configurations
experiments/         Experiment descriptions and official dataset metadata
scripts/             Training, evaluation, verification and plotting entry points
tests/               Mathematical and implementation checks
results/             Compact, immutable measurements used in the paper
figures/             Selected publication figures
docs/               Theory, data, provenance, validation and licensing
```

The small implementation retains cohesive modules rather than introducing empty model/solver abstractions. [Artifact mapping](docs/artifact_mapping.json) records source hashes and scientific renames. Historical identifiers remain only where preserving recorded data or provenance requires them.

## Installation

Python 3.10 is the validated runtime. Use a separate environment and run commands from this repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/runs/matplotlib"
```

The observed environment is PyTorch 2.4.1+cu121, NumPy 1.24.4, SciPy 1.10.1 and Matplotlib 3.7.5. `torch==2.4.1` admits this local CUDA build. A CUDA-capable PyTorch installation and compatible driver are required for full medical training. CPU execution does not require CUDA. A clean online dependency installation was not rerun; an isolated environment using these installed dependencies passed editable installation and the checks below. See [validation](docs/VALIDATION.md).

## Quick start

```bash
python scripts/quickstart.py
python scripts/analytical_controls.py
python scripts/verify_results.py
python scripts/rebuild_figures.py
```

The quick start verifies the Gaussian counterexample and runs two tiny 40-update models using the research code. Its results are demonstrations, **not the paper's results**. It writes `runs/quickstart/`; additional analytical controls write `runs/theoretical/`. Verification and publication plots use the compact recorded results without training or downloading data.

## Baseline reproduction

```bash
python scripts/workflow.py baseline --dry-run
python scripts/workflow.py baseline
```

The fixed CPU configuration uses 3×64 SELU layers, AdamW (`lr=0.001`, weight decay `1e-5`), batch 256, sigma 0.1 and 3,000 updates. Seeds are 42–44. The official runner uses batch 512; the original paper uses five seeds and an epoch/early-stopping budget. Our source/target draws and evaluation protocol also differ. This reproduces a qualitative comparison, not the original scores exactly. Official comparison snapshot: `atong01/conditional-flow-matching` commit `7c653857de4c25b979a740ef8b6a5d5ddb09b6c1`.

Both solvers share noise and target samples and are compared at matched field-call counts. DOP853 is tightened until reference changes satisfy the recorded tolerance rule. Conditional variance is evaluated separately from training loss; finite OT-bank estimates have bias and effective-sample-size limitations.

## Synthetic experiments

```bash
python scripts/workflow.py synthetic --dry-run
python scripts/workflow.py synthetic
python scripts/workflow.py robustness --dry-run
python scripts/workflow.py robustness
```

Run synthetic before robustness: the robustness manifest uses its checkpoints. The regularization study uses SiLU and strengths 0, .001, .01, .1 and 1. Validation selects minimum Euler-8 RMSE among strengths whose mean reference SW2 is at most .01 above baseline. This tolerance is not a statistical noninferiority test. The fixed robustness manifest retains the original selected cells; regenerated validation choices are not silently substituted into it.

Recorded training averaged roughly 6 seconds/model for Independent and 41–50 seconds/model for OT in the baseline, with coupling accounting for most OT time. The full regularization training summed to 52.08 wall-job minutes with four workers; robustness training/evaluation summed to 2,995/809 wall-job seconds. These are historical host-dependent measurements, not runtime promises. Full reruns are substantially larger than the quick start.

## Medical imaging experiments

```bash
python scripts/medical_download.py
python scripts/workflow.py medical --dry-run --device cuda
python scripts/workflow.py medical --device cuda
```

The downloader checks the official OrganAMNIST28 checksum, array shapes and splits. [Data documentation](docs/DATA.md) specifies source, version, normalization and license. Raw images are ignored by Git.

The full workflow runs benchmark → freeze validation thresholds → train → evaluate → aggregate. It uses a 118,769-parameter U-Net, batch 64, 30,000 updates per seed and 5k/15k/30k checkpoints. Three 256-image test subsets share source particles across solvers. Reference integration uses independently adaptive float64 DOP853 per image. Pixel and fixed pooling-feature distances have different units and no clinical-semantic interpretation.

The benchmark must pass within the configured 10-hour budget before training. Do not bypass a failed gate or use CPU smoke results as medical findings. The recorded completed stage took 8.266 hours, including about 1,339 seconds training and 28,376 seconds evaluation; reference evaluation dominates. This release does not rerun that expensive experiment. Original large checkpoints and endpoints are not distributed: new evaluation requires newly trained checkpoints. Archived metrics can be checked without them, but endpoint-level revalidation of the original run cannot be performed from this compact repository alone.

## Figure reproduction

```bash
python scripts/verify_results.py
python scripts/rebuild_figures.py
```

Outputs are in `runs/figures/publication/`: the analytical control, synthetic solver comparison, medical cancellation example, **all 108 medical contrast cells**, and full validation-strength grid. Main plots use the manuscript plotting routines; the complete-contrast and validation plots are new layouts of unchanged records. Selected versions are in `figures/`. No image enhancement or new experimental measurements are involved.

## Testing

```bash
python -m unittest discover -s tests -v
python scripts/validate_release.py
```

Checks cover regression moments, coupling, differentiation through the acceleration tangent, solver order and NFE, empirical metrics, quantile decomposition and medical diagnostics. Result verification recalculates medical contrasts, seed-clustered mean/SD, and baseline seed aggregates. The validation report distinguishes executed CPU checks from full workflows checked only for paths and configuration dependencies.

## References

- Lipman et al. *Flow Matching for Generative Modeling*. https://arxiv.org/abs/2210.02747
- Tong et al. *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport*. https://arxiv.org/abs/2302.00482
- Lipman et al. *Flow Matching Guide and Code*. https://arxiv.org/abs/2412.06264
- Yang et al. *MedMNIST v2*. https://doi.org/10.1038/s41597-022-01721-8
- Additional mathematical and numerical references: [bibliography](docs/references.bib).

No blanket license has been assigned; see [licensing and attribution](docs/LICENSING.md). This repository is intended to remain private until the owner approves public release.
