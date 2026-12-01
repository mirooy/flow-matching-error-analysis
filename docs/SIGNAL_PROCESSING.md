# Signal Processing reproduction-gap investigation

This supplement investigates the Two Moons OT-CFM NPE discrepancy without replacing the original three-seed measurements. It does not change the Generation and Inference submission.

## Protocol and interpretation

The official source reviewed is [Tong et al.](https://arxiv.org/abs/2302.00482), Table 2 and Appendix E.2, and [official code](https://github.com/atong01/conditional-flow-matching), snapshot `7c653857de4c25b979a740ef8b6a5d5ddb09b6c1`. `configs/signal_processing/official_protocol.json` records paper/code differences. The paper stops after 30 unimproved epochs; the available callback defaults to patience 100 validation checks with validation every ten epochs. The snapshot alone does not reconstruct the exact Table 2 run.

Two Moons noise .05, scaling by 2 and horizontal shift -1 match the official generator. Our fresh NumPy draw is not sklearn's exact draw, and training replacement sampling differs from shuffled epochs. Official data generation creates 12,000 points and splits 10,000/1,000/1,000. Our train/evaluation draws are generated separately. These residual differences are not proven causes of the gap.

The official squared-L2 augmentation sums coordinates, agreeing with our path-energy integrand. Its Wasserstein function with power 2 returns W2 after square-rooting EMD squared cost. Our denominator is explicitly W2 squared. Paper table text and caption differ in W2 versus W2-squared naming. We do not resolve the discrepancy by silently changing a metric. Original solver wording (RK45/rk4) also differs from the inspected default Euler solver.

## Controlled runs

- Five seeds: 42, 43, 44, 45, 46 in all three arms; no test-based selection.
- Adapted: batch 256, 3,000 updates.
- Batch-only: batch 512, 3,000 updates.
- Budget-only: batch 256, 6,000 updates.
- Everything else follows `configs/reproduction/cpu.json`. These are SELU models, not the SiLU regularization models.
- Batch changes also change examples per update and random-number consumption. Updates are matched, not wall time or number of examples.
- Identical 512 initial particles/targets, 128 directions and 257 time points in every evaluation.
- DOP853 is tightened until successive shared-noise endpoint RMSE <=1e-7; all attempts are retained locally.
- NPE is computed with both the original first 64 trajectories and all 512 trajectories, at the same 512-point transport denominator. This isolates path-energy sample count, not transport sample count or population bias.
- Temporal quadrature uses trapezoids. The 129-point subsample check is reported separately from trajectory count.
- Five seeds share a fixed training dataset: uncertainty is across initialization/training randomness, not dataset resampling.

A 100-update benchmark after ten warm-up updates estimated 40.6 seconds for batch-256/3k and 235.5 seconds for batch-512/3k on this host. Full measurements, including reference evaluation, are in the recorded results. Three independent CPU workers were used; summed durations are not elapsed wall time. No GPU training was added.

## Execution

From repository root, after installing `requirements.txt`:

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/signal_processing_gap.py --workers 3
python scripts/signal_processing_figures.py
```

Models and per-run diagnostics go to ignored `runs/signal_processing/`. Compact new results are saved in `results/signal_processing/`; historical CSV/JSON files are unchanged. Remove or choose a fresh `runs/signal_processing/` location to rerun training: completed checkpoints are reused. No exact original-paper replication is claimed.

Figures 1–3 are generated solely from compact records plus exact counterexample formulae. The exponential solver controls are copied unchanged from the existing analytical verification. Plotting needs only NumPy and Matplotlib. The figures do not depend on undistributed medical endpoints. Original medical checkpoint and endpoint reproduction limitations remain unchanged.

Timing semantics: `training_seconds` includes coupling and optimizer work; `coupling_seconds` is its measured subset. `evaluation_seconds` sums reference-integrator calls, excluding later metric/energy aggregation. Concurrent-worker and host-load differences make timing descriptive, not a controlled speedup estimate. The original and new 42–44 adapted model tensors were checked for exact equality locally; the compact records do not redistribute checkpoints.

## Completed measurements

All 15 references converged (maximum successive endpoint RMSE 2.95e-08). Means ± sample SD over five seeds:

| Arm | NPE, 64 paths | NPE, 512 paths | Reference SW2 | Training seconds | Reference-integration seconds |
|---|---|---|---|---|---|
| adapted | 0.2117 ± 0.1180 | 0.1157 ± 0.0753 | 0.1437 ± 0.0147 | 44.5516 ± 0.9649 | 48.6916 ± 4.2228 |
| batch512 | 0.1981 ± 0.0551 | 0.0789 ± 0.0315 | 0.1093 ± 0.0204 | 353.7391 ± 138.7925 | 82.9392 ± 14.7161 |
| budget6000 | 0.2242 ± 0.0328 | 0.1020 ± 0.0431 | 0.1075 ± 0.0118 | 182.7779 ± 17.3377 | 108.9017 ± 11.6976 |

The original three adapted seeds reproduce NPE64 0.254172 ± 0.111839 with identical model tensors. On those exact fields, NPE512 is 0.133771 ± 0.085304. This supports sensitivity to the finite path-energy estimate; it does not estimate population NPE or explain the original authors' exact realization.

At matched five seeds, batch 512 changes mean NPE64 only from .2117 to .1981. Doubling updates instead increases it to .2242, while both controls improve mean reference SW2. Thus neither training control alone reproduces .087 with the original estimator. Batch512/NPE512 gives .0789, close numerically to the published .087, but changes both a training factor and the evaluation estimator and remains an adapted protocol. No exact replication or statistical equivalence is claimed.

The tested temporal quadrature and matching normalization rules do not explain the original gap. Path sampling materially changes the measured value; stopping, sample realization/splitting, replacement versus epoch sampling, and run-specific upstream evaluation details remain unresolved. The finite 512-point transport denominator was held fixed, not calibrated against a population value. Paired changes and all negative observations are retained. No selection used the test measurements.

Timing varied substantially across the batch512 runs (about 249–542 seconds). Benchmark extrapolation underestimated later durations. The tasks ran concurrently on a shared host; timings do not establish an algorithmic runtime ratio. No extra GPU hours were used.
