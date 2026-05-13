# Matched NCC Story

Matched NCC is the featured public example because it most directly reflects the paper's deployment-motivated setting. Each failure is compared to controls that are both at risk and matched on design variables.

The public release will demonstrate this with simulated matching variables rather than restricted OPTN donor or EPTS fields.

The workflow is:

1. Generate or load target data with outcome, time, features, and matching variables.
2. Build matched NCC comparability sets.
3. Train a target-only matched NCC student as the internal baseline.
4. Train teacher-guided matched NCC students with component-wise KL and competing transfer methods.
5. Evaluate with survival metrics and matched/stratified metrics, including stratified C-index and stratified predictive deviance.

For teacher-guided examples, `eta` should be selected on target validation data. The public helper `fit_component_kl_with_eta_selection()` uses stratified predictive deviance by default when matching variables are supplied.

Implementation detail: matched NCC reuses `component_partial_likelihood_loss()`
inside each matched sampled risk set. The matching variables affect which
controls are eligible for a case; after that set is built, the local
partial-likelihood form is the same component criterion used by Cox and NCC.
