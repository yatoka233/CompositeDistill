# Method Overview

CompositeDistill separates two choices:

- **Base objective**: Cox, NCC, or matched NCC. This is what the student
  optimizes without teacher guidance.
- **Transfer method**: component-wise KL, MSE distillation, fine-tuning, or
  CoxKL where applicable. This determines how teacher information enters
  training.

The proposed method is component-wise KL. For each comparability set, teacher
and student scores induce locally normalized distributions over the restricted
outcome space. The KL term aligns these local distributions and is weighted by
`eta`.

Implementation detail: Cox, NCC, and matched NCC share the same local component
criterion, `component_partial_likelihood_loss()`. The objective-specific
behavior is in the comparability-set construction: full risk sets for Cox,
sampled risk sets for NCC, and matched sampled risk sets for matched NCC.

When `temperature` is used with component-wise KL, both the teacher and student
scores are scaled before local normalization.

`eta = 0` recovers target-only training. Larger values increase teacher
guidance and should be tuned on target fit data without using the held-out test
cohort.

Fine-tuning is implemented as an initialization baseline: compatible shared
parameters are copied from a teacher model into the student, and the student is
then trained with the target base objective. This is useful when teacher and
student input layers differ because the teacher has more features than the
student.

The public workflow helpers use the same fit protocol. The target-only baseline
selects neural-network and optimizer parameters by Optuna cross-validation
inside the fit cohort's training split, then fits the final target-only student
with the fit-validation split used only for early stopping. The ComponentKL
workflow adds a second Optuna stage: after fixing those neural-network
parameters, it selects `eta` and `temperature` by another cross-validation
search inside the fit cohort's training split. In both workflows, test data is
held out before calling the fit helper and is passed separately to
`evaluate_fit()`.

The broad paper theory applies to locally normalized composite likelihoods, but
this release focuses on the implemented and paper-central cases: NCC and
matched NCC students, with Cox as a special case and comparison objective.
