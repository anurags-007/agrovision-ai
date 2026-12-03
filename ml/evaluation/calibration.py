"""Confidence calibration via Temperature Scaling and Expected Calibration Error (ECE)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error across confidence bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        prop_in_bin = float(np.mean(in_bin))
        if prop_in_bin > 0.0:
            acc_in_bin = float(np.mean(accuracies[in_bin]))
            avg_conf_in_bin = float(np.mean(confidences[in_bin]))
            ece += abs(avg_conf_in_bin - acc_in_bin) * prop_in_bin
    return float(ece)


def fit_temperature(
    logits: torch.Tensor,
    labels: torch.Tensor,
    init_temp: float = 1.0,
    max_iter: int = 100,
) -> float:
    """Fit a scalar temperature T > 0 on validation logits to minimize CrossEntropy NLL."""
    temperature = nn.Parameter(torch.tensor([init_temp], dtype=torch.float32))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([temperature], lr=0.05, max_iter=max_iter)

    def _eval():
        optimizer.zero_grad()
        temp_clamped = torch.clamp(temperature, min=0.25, max=10.0)
        loss = criterion(logits / temp_clamped, labels)
        loss.backward()
        return loss

    optimizer.step(_eval)
    fitted = float(torch.clamp(temperature.detach(), min=0.25, max=10.0).item())
    return round(fitted, 4)
