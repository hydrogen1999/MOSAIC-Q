from __future__ import annotations

from dataclasses import dataclass

import dimod
import numpy as np

from experiments.portfolio.randomized_encoding import MultiGroundTruth, portfolio_multi

@dataclass(frozen=True)
class GadgetTruth:
    base: MultiGroundTruth
    aux_vars: list           # auxiliary (z) variable ids
    aux_pairs: list          # (var_i, var_j) each z reifies as x_i AND x_j
    n_aux: int

def _add_and_gadget(bqm: dimod.BinaryQuadraticModel, xi: int, xj: int, z: int, p: float) -> None:

    bqm.add_quadratic(xi, xj, p)
    bqm.add_quadratic(xi, z, -2.0 * p)
    bqm.add_quadratic(xj, z, -2.0 * p)
    bqm.add_linear(z, 3.0 * p)

def portfolio_gadget(n: int, seed: int = 0, *, n_aux: int = 3, n_constraints: int = 1,
                     alpha: float = 0.5, max_bits: int = 3
                     ) -> tuple[dimod.BinaryQuadraticModel, dict, GadgetTruth]:

    bqm_bin, dm, gt = portfolio_multi(n, seed=seed, n_constraints=n_constraints, alpha=alpha,
                                      max_bits=max_bits)
    # portfolio_multi returns SPIN; rebuild in BINARY to append gadgets cleanly
    bqm = bqm_bin.change_vartype(dimod.BINARY, inplace=False)
    rng = np.random.default_rng(seed + 7919)
    share = list(dm.share_bits)
    scale = float(np.abs(np.array(list(bqm.quadratic.values()))).max())
    vid = 1 + max(bqm.variables)

    aux_vars, aux_pairs = [], []
    for _ in range(n_aux):
        xi, xj = (int(x) for x in rng.choice(share, size=2, replace=False))
        z = vid
        vid += 1
        _add_and_gadget(bqm, xi, xj, z, p=5.0 * scale)       # strong reification penalty
        bqm.add_linear(z, -float(rng.uniform(0.5, 1.5)) * scale)  # load-bearing reward on z
        aux_vars.append(z)
        aux_pairs.append((xi, xj))

    roles = {}
    for v in dm.share_bits:
        roles[v] = ("share", dm.share_bits[v])
    for v in dm.slack_bits:
        roles[v] = ("slack", dm.slack_bits[v])
    for v in aux_vars:
        roles[v] = ("aux", None)

    truth = GadgetTruth(gt, aux_vars, aux_pairs, n_aux)
    return bqm.change_vartype(dimod.SPIN, inplace=False), roles, truth
