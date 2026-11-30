# Numerical accuracy and distributional accuracy

A converged solver follows the learned field accurately. It need not bring its output closer to the data distribution: a coarse solver's bias can compensate for field error.

For `x′ = v(t,x)`, material acceleration is `a = ∂t v + (Dx v)v`. Under smoothness, Euler's one-step defect is `h² a/2 + O(h³)`. Global error also depends on propagation through the field Jacobian and the directions of accumulated defects. A geometrically straight path can have variable speed, so straightness alone does not control integration error.

An exact counterexample uses `Z ~ N(0,s²)`, target `N(c,s²)`, and `v(t,x)=c+kt`, with c,k>0. The exact endpoint is `Z+c+k/2`; Euler with N steps yields `Z+c+k/2−k/(2N)`. Thus endpoint RMSE is `k/(2N)` while target W2 is `k(1−1/N)/2`: refinement improves numerical accuracy and worsens distributional accuracy. Heun integrates this time-affine field exactly. This is a prescribed-field counterexample, not a trained-model measurement.

With finite second moments and shared initial noise, `|W2(p_h,q)−W2(p_*,q)| ≤ W2(p_h,p_*) ≤ RMSE`. This bound limits the magnitude but not the sign of a quality change.

For equal-sized samples and fixed shared unit projection directions, independently sort projected low-NFE, reference and target samples as L,R,Y. Using a mean squared norm over directions and samples, `T=||L−Y||²=M+D+C`, where `M=||R−Y||²`, `D=||L−R||²` and `C=2<R−Y,L−R>`. At fixed model/reference, worsening despite decreasing D occurs exactly when `ΔC>−ΔD`. This empirical squared sliced-Wasserstein identity is not a decomposition of full-dimensional W2 or a particle-level causal explanation. M includes smoothing and finite-sample effects; the legacy CSV key `model_error_squared` must not be read as pure approximation error.

Conditional regression separates approximation error from conditional velocity variance by orthogonality: `E||v−U||²=E||v−E[U|t,X]||²+E Var(U|t,X)`. Changing coupling changes the conditional law. Independent finite-mixture moments are analytically measurable; finite OT-bank posterior estimates are self-normalized and may be biased.

The truncation, conditional-expectation and Wasserstein arguments are standard foundations. The Gaussian construction and application of quantile accounting illustrate the present research question; acceleration regularization itself is not claimed as novel. See `docs/references.bib`.
