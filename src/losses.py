"""Per-cell masked multi-head classification loss.

Every cell whose label is a model prelabel or whose dimension is not relevant carries ``IGNORE_INDEX`` and never
enters the loss. Each dimension is averaged over its own valid cells and the six dimension losses are combined with
weights (default 1/6 each, mirroring the unweighted mean of the six macro F1 scores).

Loss types, all with class statistics from the training fold only:

- ``ce``: plain cross entropy.
- ``weighted_ce``: cross entropy with smoothed inverse-frequency class weights ``n_c ** -gamma``, normalised so the
  frequency-weighted mean weight is 1 (the loss scale stays comparable to ``ce``).
- ``logit_adjusted``: Menon et al. (2021) logit adjustment, ``logits + tau * log(prior)`` inside the loss only;
  at inference the raw logits are balanced (the prior is "subtracted" by never adding it).
- ``focal``: focal loss (Lin et al. 2017) with ``focal_gamma``, optionally with the class weights as alpha.

Optional per-cell ``sample_weights`` (e.g. 0.5 for human labels of non-relevant cells): each dimension then averages
``weight * loss`` over its valid cells, divided by the weight sum. Without them the loss is exactly the unweighted one.

Optional knowledge distillation (``distill_alpha > 0`` and teacher logits in the batch): temperature-scaled
``T^2 * KL(softmax(teacher / T) || softmax(student / T))`` on the cells whose teacher mask is set. By default only on
cells without a human target (model prelabels, unlabelled dev images): ``L = CE_human + alpha * KD``. With
``distill_on_human`` also on human cells: ``L = (1 - alpha) * CE_human + alpha * KD``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .constants import DIMENSIONS, IGNORE_INDEX, NUM_CLASSES

LOSS_TYPES = ("ce", "weighted_ce", "logit_adjusted", "focal")


def class_counts_from_targets(targets: np.ndarray, smoothing: float = 1.0) -> dict[str, np.ndarray]:
    """Per-dimension class counts from an (N, 6) target matrix, with additive smoothing for empty classes."""
    counts = {}
    for column, dimension in enumerate(DIMENSIONS):
        valid = targets[:, column][targets[:, column] != IGNORE_INDEX]
        counts[dimension] = np.bincount(valid, minlength=NUM_CLASSES[dimension]).astype(np.float64) + smoothing
    return counts


class MultiHeadClassificationLoss(nn.Module):
    def __init__(
        self,
        loss_type: str = "ce",
        class_counts: Mapping[str, Sequence[float]] | None = None,
        dimension_weights: Mapping[str, float] | None = None,
        gamma: float = 0.5,
        tau: float = 1.0,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.0,
        distill_alpha: float = 0.0,
        distill_temp: float = 2.0,
        distill_on_human: bool = False,
    ):
        super().__init__()
        self.distill_alpha = float(distill_alpha)
        self.distill_temp = float(distill_temp)
        self.distill_on_human = bool(distill_on_human)
        if loss_type not in LOSS_TYPES:
            raise ValueError(f"loss_type must be one of {LOSS_TYPES}, got {loss_type!r}")
        if loss_type != "ce" and class_counts is None:
            raise ValueError(f"loss_type={loss_type!r} needs class_counts from the training fold")
        self.loss_type = loss_type
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing
        weights = dimension_weights or {dimension: 1.0 / len(DIMENSIONS) for dimension in DIMENSIONS}
        self.dimension_weights = {dimension: float(weights.get(dimension, 0.0)) for dimension in DIMENSIONS}
        for dimension in DIMENSIONS:
            n_classes = NUM_CLASSES[dimension]
            counts = (
                torch.as_tensor(np.asarray(class_counts[dimension], dtype=np.float64), dtype=torch.float32)
                if class_counts is not None
                else torch.ones(n_classes)
            )
            if counts.numel() != n_classes:
                raise ValueError(f"{dimension}: {counts.numel()} class counts for {n_classes} classes")
            counts = counts.clamp_min(1.0)
            prior = counts / counts.sum()
            class_weights = counts.pow(-gamma)
            class_weights = class_weights / (class_weights * prior).sum()  # E_prior[w] = 1
            self.register_buffer(f"log_prior_{dimension}", tau * prior.log(), persistent=False)
            self.register_buffer(f"class_weights_{dimension}", class_weights, persistent=False)

    def dimension_loss(
        self, dimension: str, logits: torch.Tensor, targets: torch.Tensor, sample_weights: torch.Tensor | None = None
    ) -> torch.Tensor:
        valid = targets != IGNORE_INDEX
        if sample_weights is not None:
            valid = valid & (sample_weights > 0)
        if not bool(valid.any()):
            # keeps the graph connected (and every head in the gradient) without contributing
            return logits.sum() * 0.0
        if sample_weights is not None:
            return self._weighted_dimension_loss(dimension, logits[valid].float(), targets[valid], sample_weights[valid].float())
        logits = logits[valid].float()
        targets = targets[valid]
        weights = getattr(self, f"class_weights_{dimension}")
        if self.loss_type == "ce":
            return F.cross_entropy(logits, targets, label_smoothing=self.label_smoothing)
        if self.loss_type == "weighted_ce":
            per_cell = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.label_smoothing)
            cell_weights = weights[targets]
            return (per_cell * cell_weights).sum() / cell_weights.sum()
        if self.loss_type == "logit_adjusted":
            adjusted = logits + getattr(self, f"log_prior_{dimension}")
            return F.cross_entropy(adjusted, targets, label_smoothing=self.label_smoothing)
        log_probs = F.log_softmax(logits, dim=-1)
        target_log_probs = log_probs.gather(1, targets[:, None]).squeeze(1)
        focal = (1.0 - target_log_probs.exp()).pow(self.focal_gamma) * -target_log_probs
        return focal.mean()

    def _weighted_dimension_loss(self, dimension, logits, targets, cell_weights) -> torch.Tensor:
        if self.loss_type == "weighted_ce":
            cell_weights = cell_weights * getattr(self, f"class_weights_{dimension}")[targets]
        if self.loss_type == "logit_adjusted":
            logits = logits + getattr(self, f"log_prior_{dimension}")
        if self.loss_type == "focal":
            target_log_probs = F.log_softmax(logits, dim=-1).gather(1, targets[:, None]).squeeze(1)
            per_cell = (1.0 - target_log_probs.exp()).pow(self.focal_gamma) * -target_log_probs
        else:
            per_cell = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.label_smoothing)
        return (per_cell * cell_weights).sum() / cell_weights.sum()

    def distillation_loss(self, logits: torch.Tensor, teacher: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
        """Mean over ``cells`` of ``T^2 * KL(teacher || student)`` at temperature T; 0 (graph kept) if no cell."""
        if not bool(cells.any()):
            return logits.sum() * 0.0
        temperature = self.distill_temp
        student = F.log_softmax(logits[cells].float() / temperature, dim=-1)
        target = F.log_softmax(teacher[cells].float() / temperature, dim=-1)
        kl = (target.exp() * (target - student)).sum(-1)
        return temperature**2 * kl.mean()

    def forward(
        self,
        logits: Mapping[str, torch.Tensor],
        targets: Mapping[str, torch.Tensor] | torch.Tensor,
        sample_weights: torch.Tensor | None = None,
        teacher_logits: Mapping[str, torch.Tensor] | torch.Tensor | None = None,
        teacher_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Total loss and the detached per-dimension losses.

        ``targets``: dict or (B, 6) tensor. ``sample_weights``: optional (B, 6) per-cell weights. ``teacher_logits``:
        dict or flat (B, 41) tensor (dimensions concatenated in ``DIMENSIONS`` order) with a (B, 6) ``teacher_mask``.
        """
        if isinstance(targets, torch.Tensor):
            targets = {dimension: targets[:, column] for column, dimension in enumerate(DIMENSIONS)}
        if isinstance(teacher_logits, torch.Tensor):
            teacher_logits = dict(zip(DIMENSIONS, torch.split(teacher_logits, [NUM_CLASSES[d] for d in DIMENSIONS], dim=1)))
        distill = self.distill_alpha > 0 and teacher_logits is not None and teacher_mask is not None
        total = None
        parts = {}
        kd_total = 0.0
        for column, dimension in enumerate(DIMENSIONS):
            device = logits[dimension].device
            dimension_targets = targets[dimension].to(device)
            weights = sample_weights[:, column].to(device) if sample_weights is not None else None
            loss = self.dimension_loss(dimension, logits[dimension], dimension_targets, weights)
            parts[dimension] = float(loss.detach())
            if distill:
                cells = teacher_mask[:, column].to(device).bool()
                if not self.distill_on_human:
                    cells = cells & (dimension_targets == IGNORE_INDEX)
                kd = self.distillation_loss(logits[dimension], teacher_logits[dimension].to(device), cells)
                kd_total += float(kd.detach()) * self.dimension_weights[dimension]
                human_weight = (1.0 - self.distill_alpha) if self.distill_on_human else 1.0
                loss = human_weight * loss + self.distill_alpha * kd
            weighted = self.dimension_weights[dimension] * loss
            total = weighted if total is None else total + weighted
        if distill:
            parts["kd"] = kd_total
        return total, parts
