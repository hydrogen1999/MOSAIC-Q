from __future__ import annotations

from dataclasses import dataclass

import dimod
import numpy as np

@dataclass(frozen=True)
class DecodeMap:

    bit_to_px_case: dict[int, tuple[int, int]]
    n_pixels: int
    n_cases: int

@dataclass(frozen=True)
class GroundTruth:
    image: np.ndarray        # (dims, dims, 3)
    weight: np.ndarray       # (N, N) pairwise squared colour distance
    gamma: float
    labels: np.ndarray       # (N,) true segment of each pixel
    dims: int
    n_cases: int

def _add_square(bqm: dimod.BinaryQuadraticModel, terms: list[tuple[int, float]],
                scale: float, const: float = 0.0) -> None:

    for v1, c1 in terms:
        for v2, c2 in terms:
            p = scale * c1 * c2
            if v1 == v2:
                bqm.add_linear(v1, p)
            else:
                bqm.add_quadratic(v1, v2, p)
    for v, c in terms:
        bqm.add_linear(v, 2.0 * scale * const * c)
    bqm.offset += scale * const * const

def random_image(dims: int, num_segments: int, rng: np.random.Generator,
                 noise: float = 4.0) -> tuple[np.ndarray, np.ndarray]:

    labels = np.zeros((dims, dims), dtype=int)
    colors = rng.integers(30, 226, (num_segments, 3)).astype(float)
    img = np.zeros((dims, dims, 3), dtype=float)
    for s, rows in enumerate(np.array_split(np.arange(dims), num_segments)):
        labels[rows, :] = s
        img[rows, :, :] = colors[s]
    img = img + noise * rng.standard_normal(img.shape)
    return img, labels.reshape(-1)  # row-major: pixel i = x*cols + y

def qubo_from_image(img: np.ndarray, num_segments: int, gamma: float | None = None
                    ) -> tuple[dimod.BinaryQuadraticModel, DecodeMap, np.ndarray, float]:

    dims = img.shape[0]
    n = dims * dims
    k = num_segments
    colors = img.reshape(n, 3)
    diff = colors[:, None, :] - colors[None, :, :]
    weight = np.sum(diff * diff, axis=2)  # (N, N) squared colour distance
    if gamma is None:
        gamma = float(weight.max()) * n + 1.0  # dominate the objective -> one-hot enforced

    bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
    bit_to_px_case = {i * k + c: (i, c) for i in range(n) for c in range(k)}
    for i in range(n):
        for j in range(i + 1, n):
            w = float(weight[i, j])
            if w == 0.0:
                continue
            for c in range(k):
                bqm.add_quadratic(i * k + c, j * k + c, w)
    for i in range(n):
        _add_square(bqm, [(i * k + c, 1.0) for c in range(k)], gamma, const=-1.0)

    dm = DecodeMap(bit_to_px_case, n, k)
    return bqm.change_vartype(dimod.SPIN, inplace=False), dm, weight, float(gamma)

def image_seg_qubo(dims: int, num_segments: int, seed: int = 0, *, gamma: float | None = None,
                   noise: float = 4.0) -> tuple[dimod.BinaryQuadraticModel, DecodeMap, GroundTruth]:

    rng = np.random.default_rng(seed)
    img, labels = random_image(dims, num_segments, rng, noise=noise)
    bqm, dm, weight, gamma_used = qubo_from_image(img, num_segments, gamma)
    gt = GroundTruth(img, weight, gamma_used, labels, dims, num_segments)
    return bqm, dm, gt

def analytic_energy(assignment: np.ndarray, gt: GroundTruth) -> float:

    n = gt.dims * gt.dims
    same = assignment[:, None] == assignment[None, :]
    e = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if same[i, j]:
                e += float(gt.weight[i, j])
    return e
