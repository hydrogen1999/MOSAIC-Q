from __future__ import annotations

import math
from dataclasses import dataclass

import dimod
import numpy as np

from experiments.portfolio.generator import DecodeMap, _add_square

@dataclass(frozen=True)
class MultiGroundTruth:
    sigma: np.ndarray            # (n,n) covariance
    price: np.ndarray            # (n,)
    ret: np.ndarray              # (n,)
    alpha: float
    a_c: list                    # list of (n,) constraint coefficient vectors (a_c[0] = price = budget)
    gamma_c: list                # list of penalty weights
    n_constraints: int
    n_decoys: int

def portfolio_multi(n: int, seed: int = 0, *, n_constraints: int = 1, n_decoys: int = 0,
                    alpha: float = 0.5, n_factors: int = 3, max_bits: int = 3
                    ) -> tuple[dimod.BinaryQuadraticModel, DecodeMap, MultiGroundTruth]:

    rng = np.random.default_rng(seed)
    fac = 0.4 * rng.standard_normal((n, n_factors))
    sigma = fac @ fac.T + np.diag(rng.uniform(0.05, 0.25, n))
    price = rng.uniform(10.0, 100.0, n)
    ret = rng.uniform(-0.02, 0.05, n)
    cov_price = sigma * np.outer(price, price)

    bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
    vid = 0
    share_atoms: list[list[tuple[int, float]]] = []
    share_bits: dict[int, tuple[int, int]] = {}
    budget = 6.0 * float(np.median(price))
    max_shares = np.minimum(2 ** max_bits - 1, np.maximum(1, np.floor(budget / price)).astype(int))
    for s in range(n):
        ks = max(1, int(math.ceil(math.log2(int(max_shares[s]) + 1))))
        atoms = []
        for b in range(ks):
            atoms.append((vid, float(2 ** b)))
            share_bits[vid] = (s, 2 ** b)
            vid += 1
        share_atoms.append(atoms)

    # objective: alpha * risk - returns
    for a in range(n):
        for b in range(n):
            for va, ca in share_atoms[a]:
                for vb, cb in share_atoms[b]:
                    p = alpha * float(cov_price[a, b]) * ca * cb
                    if va == vb:
                        bqm.add_linear(va, p)
                    else:
                        bqm.add_quadratic(va, vb, p)
    for s in range(n):
        r_s = float(price[s] * ret[s])
        for var, pv in share_atoms[s]:
            bqm.add_linear(var, -r_s * pv)

    # K linear constraints -> penalties, each with its own slack + weight
    g = float(price.min())
    slack_bits: dict[int, float] = {}
    a_c_list, gamma_c_list = [], []
    for c in range(n_constraints):
        a_c = price.copy() if c == 0 else rng.uniform(0.5, 2.0, n) * float(np.median(price))
        base = float(a_c @ max_shares)
        Bc = 0.7 * base
        gamma_c = 10.0 * alpha * float(np.abs(cov_price).max()) * float(max_shares.max() ** 2)
        gamma_c *= (1.0 if c == 0 else float(rng.uniform(0.3, 3.0)))  # unknown, varied per constraint
        kz = max(1, int(math.ceil(math.log2(Bc / g + 1))))
        terms = [(var, float(a_c[s]) * pv) for s in range(n) for var, pv in share_atoms[s]]
        for b in range(kz):
            pv = g * (2 ** b)
            terms.append((vid, pv))
            slack_bits[vid] = pv
            vid += 1
        _add_square(bqm, terms, gamma_c, const=-Bc)
        a_c_list.append(a_c)
        gamma_c_list.append(gamma_c)

    # decoy bits: weak random couplings to a few real bits (no semantic meaning)
    real = list(range(vid))
    for _ in range(n_decoys):
        for _ in range(rng.integers(2, 5)):
            j = int(rng.choice(real))
            bqm.add_quadratic(vid, j, float(rng.uniform(-1, 1)) * float(np.abs(cov_price).max()))
        vid += 1

    dm = DecodeMap(share_bits, slack_bits, g, n)
    gt = MultiGroundTruth(sigma, price, ret, float(alpha), a_c_list, gamma_c_list,
                          n_constraints, n_decoys)
    return bqm.change_vartype(dimod.SPIN, inplace=False), dm, gt
