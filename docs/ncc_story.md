# NCC Story

The main public workflow is a data-limited NCC student trained on sampled risk-set comparability sets. For each observed failure, the NCC objective compares the case to a small set of sampled controls from the risk set.

Without transfer, the student optimizes the ordinary NCC objective.

In implementation, the NCC objective is represented by first sampling the NCC
comparability sets and then applying `component_partial_likelihood_loss()` to
each set. This is why the shared loss file does not contain a separate
closed-form "NCC loss": the NCC-specific part is the sampled risk-set design.

With transfer, the student keeps the same NCC comparability sets and adds a transfer method. The proposed method is component-wise KL: teacher and student scores are normalized within the same sampled set, and the student is guided by the teacher-induced local distribution.

This mirrors the paper story: the teacher provides external relative-risk information while the target NCC student remains anchored to target-cohort outcomes.
