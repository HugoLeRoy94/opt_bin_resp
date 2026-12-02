"""Nested Monte Carlo bounds on I(Y;X) for outputs that fire independently
given the input, with known firing probabilities.

X is a sniff, Y the binary response of C outputs (cells or receptors). Output c
fires with probability A_c(x), independently, so p(y|x) is known exactly:

    log p(y|x) = sum_c [ y_c log A_c(x) + (1 - y_c) log(1 - A_c(x)) ]

p(y) = E_x p(y|x) is not, and is estimated from N inner sniffs x_1..x_N drawn
independently of the outer pair (x_i, y_i), y_i ~ p(y|x_i):

    lower  I >= E log p(y_i|x_i) / [ (p(y_i|x_i) + sum_j p(y_i|x_j)) / (N + 1) ]
    upper  I <= E log p(y_i|x_i) / [ sum_j p(y_i|x_j) / N ]

Both hold in expectation over the samples and close as N grows; the lower one
cannot exceed log2(N + 1). Ref: Poole et al., "On Variational Bounds of Mutual
Information", ICML 2019 (InfoNCE and leave-one-out bounds with known p(y|x)).

The firing noise is never counted: it enters through p(y|x) exactly, so the
cost in samples is set by the MI, not by H(Y). Counting needs B >> 2^H(Y).

Diagnostic, self_weight: mean over i of p(y_i|x_i) / (p(y_i|x_i) + sum_j p(y_i|x_j)),
the share of the own sniff in the lower bound's average. Near 0 the inner
sniffs explain y_i well and the bounds are close; near 1 they do not, N is too
small and the two bounds separate.
"""
import math

import torch

EPS = 1e-12


def _log_terms(A):
    """Per-output log-odds and the all-silent log-probability, float64."""
    A = A.double().clamp(EPS, 1.0 - EPS)
    log_off = torch.log1p(-A)
    return torch.log(A) - log_off, log_off.sum(dim=1)


@torch.no_grad()
def nested_mc_mi(A_outer, A_inner, chunk=256, generator=None):
    """Bounds on I(Y;X) in bits.

    A_outer: (M, C) firing probabilities of the outer sniffs; y_i is drawn here.
    A_inner: (N, C) firing probabilities of N independent inner sniffs.
    """
    M, N = A_outer.shape[0], A_inner.shape[0]
    odds_in, off_in = _log_terms(A_inner)                 # (N, C), (N,)
    lower, upper, self_w = [], [], []
    for i0 in range(0, M, chunk):
        A = A_outer[i0:i0 + chunk]
        y = torch.bernoulli(A.float(), generator=generator).double()
        odds_out, off_out = _log_terms(A)
        own = (y * odds_out).sum(1) + off_out                # log p(y_i | x_i)
        cross = y @ odds_in.T + off_in                       # log p(y_i | x_j), (m, N)
        lse_in = torch.logsumexp(cross, dim=1)
        lse_all = torch.logaddexp(lse_in, own)
        lower.append(own - (lse_all - math.log(N + 1)))
        upper.append(own - (lse_in - math.log(N)))
        self_w.append(torch.exp(own - lse_all))
    lower = torch.cat(lower) / math.log(2)
    upper = torch.cat(upper) / math.log(2)
    self_w = torch.cat(self_w)
    sem = lambda t: (t.std() / math.sqrt(M)).item()
    return dict(
        mutual_information_nested_lower=lower.mean().item(),
        mutual_information_nested_upper=upper.mean().item(),
        mutual_information_nested_lower_sem=sem(lower),
        mutual_information_nested_upper_sem=sem(upper),
        nested_self_weight=self_w.mean().item(),
        nested_outer=M, nested_inner=N)
