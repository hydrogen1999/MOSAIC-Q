import numpy as np

from experiments.image_seg.generator import analytic_energy, image_seg_qubo

def _onehot_spin(assign, n, k):

    return {i * k + c: (1 if assign[i] == c else -1) for i in range(n) for c in range(k)}

def test_energy_roundtrip_exact():
    for seed in range(5):
        for dims, k in [(3, 2), (4, 3), (3, 4)]:
            bqm, dm, gt = image_seg_qubo(dims, k, seed=seed)
            n = dims * dims
            rng = np.random.default_rng(100 + seed)
            for _ in range(10):
                assign = rng.integers(0, k, n)
                e_bqm = bqm.energy(_onehot_spin(assign, n, k))
                e_an = analytic_energy(assign, gt)
                assert abs(e_bqm - e_an) < 1e-6 * (1 + abs(e_an)), \
                    f"dims={dims} k={k} seed={seed}: bqm {e_bqm} vs analytic {e_an}"

def test_penalty_enforces_onehot_ground_state():

    import itertools
    bqm, dm, gt = image_seg_qubo(2, 2, seed=0)          # 4 pixels x 2 cases = 8 bits
    bin_bqm = bqm.change_vartype("BINARY", inplace=False)
    n, k = 4, 2
    best_e, best_valid = float("inf"), False
    for bits in itertools.product([0, 1], repeat=8):
        e = bin_bqm.energy({v: bits[v] for v in range(8)})
        if e < best_e:
            best_e = e
            best_valid = all(sum(bits[i * k + c] for c in range(k)) == 1 for i in range(n))
    assert best_valid, "one-hot penalty failed to make the ground state a valid labelling"

def test_shapes():
    bqm, dm, gt = image_seg_qubo(4, 3, seed=1)
    assert dm.n_pixels == 16 and dm.n_cases == 3
    assert bqm.num_variables == 16 * 3
    assert gt.weight.shape == (16, 16)
    assert np.allclose(gt.weight, gt.weight.T) and np.allclose(np.diag(gt.weight), 0)
