"""Identical cells grouped into one column.

Cells with identical abundance rows W are structurally interchangeable: they see
the same drive and differ only by independent output noise. Grouping them turns
the response from "which cells fired" into "how many fired in each group", which
shrinks the alphabet from 2^C to prod_j (n_j + 1) without losing information,
because the labelled entropy is recovered by adding back the multiplicity term
log2 prod_j choose(n_j, k_j).

Groups are fixed by identical W rows. They are never inferred from similar
sampled activities, which would make the grouping depend on the draw.

n_j = size of group j. C = sum_j n_j = number of cells. J = number of groups.
"""
import math

import torch
import torch.nn as nn

from estimate.entropy import KT_EPS

class CellGrouping(nn.Module):
    """Grouping metadata and per-group operations; never builds joint states."""

    def __init__(self, W):
        super().__init__()
        if W.ndim != 2 or min(W.shape) == 0:
            raise ValueError("Grouping requires a nonempty cell abundance matrix W.")
        _, inverse, sizes = torch.unique(W.detach(), dim=0, return_inverse=True,
                                        return_counts=True)
        self.n_cells = W.shape[0]
        self.n_groups = sizes.numel()
        self.n_states = math.prod((sizes + 1).tolist())  # Python int: no overflow
        self.register_buffer("cell_to_group", inverse)
        self.register_buffer("group_sizes", sizes)

    @staticmethod
    def log_choose(n, k):
        return (torch.lgamma(n.double() + 1) - torch.lgamma(k.double() + 1)
                - torch.lgamma((n - k).double() + 1))

    def probabilities(self, activity):
        if activity.ndim != 2 or activity.shape[1] != self.n_cells or not activity.shape[0]:
            raise ValueError(f"Expected nonempty (batch, {self.n_cells}) cell activity.")
        a = activity if activity.dtype == torch.float64 else activity.float()
        a = a.clamp(KT_EPS, 1 - KT_EPS)
        # Average duplicates so partial gradients agree with the ungrouped loss.
        total = a.new_zeros((a.shape[0], self.n_groups)).scatter_add(
            1, self.cell_to_group[None, :].expand(a.shape[0], -1), a)
        return (total / self.group_sizes).clamp(KT_EPS, 1 - KT_EPS)
