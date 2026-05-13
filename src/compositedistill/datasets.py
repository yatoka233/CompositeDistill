from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class SurvivalDataset(Dataset):
    """Ordinary right-censored survival dataset sorted by observed time.

    Used for the Cox / DeepSurv special case. The target tensor stores
    ``[event, time]`` so the training loop can share code with StratumDataset.
    """

    def __init__(
        self,
        X: np.ndarray,
        event: np.ndarray,
        time: np.ndarray,
        *,
        teacher_score: Optional[np.ndarray] = None,
    ) -> None:
        order = np.argsort(time, kind="mergesort")
        self.X = torch.as_tensor(np.asarray(X)[order], dtype=torch.float32)
        y = np.column_stack([np.asarray(event)[order], np.asarray(time)[order]])
        self.y = torch.as_tensor(y, dtype=torch.float32)
        self.teacher_score = (
            None
            if teacher_score is None
            else torch.as_tensor(np.asarray(teacher_score)[order], dtype=torch.float32)
        )

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, index: int):
        if self.teacher_score is None:
            return self.X[index], self.y[index]
        return self.X[index], self.y[index], self.teacher_score[index]


class StratumDataset(Dataset):
    """Dataset where each item is one NCC or matched NCC comparability set.

    ``strata_indices`` contains original row indices such as
    ``[case, control_1, control_2, ...]``. Each item is sorted by observed time
    before it is returned because the component partial-likelihood loss uses
    risk-set suffix sums.
    """

    def __init__(
        self,
        X: np.ndarray,
        event: np.ndarray,
        time: np.ndarray,
        strata_indices: Sequence[Sequence[int]],
        *,
        teacher_score: Optional[np.ndarray] = None,
    ) -> None:
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.column_stack([np.asarray(event), np.asarray(time)]).astype(np.float32)
        self.teacher_score = (
            None
            if teacher_score is None
            else np.asarray(teacher_score, dtype=np.float32)
        )
        self.strata_indices = [np.asarray(indices, dtype=np.int64) for indices in strata_indices]

    def __len__(self) -> int:
        return len(self.strata_indices)

    def __getitem__(self, index: int):
        idx = self.strata_indices[index]
        Xs = self.X[idx]
        ys = self.y[idx]
        order = np.argsort(ys[:, 1], kind="mergesort")
        Xs = torch.as_tensor(Xs[order], dtype=torch.float32)
        ys = torch.as_tensor(ys[order], dtype=torch.float32)

        if self.teacher_score is None:
            return Xs, ys
        scores = torch.as_tensor(self.teacher_score[idx][order], dtype=torch.float32)
        return Xs, ys, scores


def stratum_collate(batch):
    """Keep variable-length strata as lists for per-component loss evaluation.

    PyTorch's default collate would try to stack strata, but NCC strata can have
    different lengths when too few controls are available. The trainer therefore
    receives lists and evaluates each component separately.
    """

    xs, ys, scores = [], [], []
    for item in batch:
        if len(item) == 2:
            x, y = item
            score = None
        else:
            x, y, score = item
        xs.append(x)
        ys.append(y)
        scores.append(score)
    return xs, ys, scores
