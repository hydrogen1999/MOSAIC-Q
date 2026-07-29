# Hardware-Aware Inference Attacks on Quantum-Annealing Optimization

Code and data accompanying an anonymous AAAI 2027 submission.

We study whether the *compiled* form of an optimization problem submitted to a
quantum annealer protects the client that sends it. An honest-but-curious
provider, seeing only the submitted physical Ising Hamiltonian (no embedding
map, zero anneals), reconstructs the client's logical *and* semantic problem
across three applications, and we show that no utility-preserving physical-layer
defense stops an adaptive adversary. Everything runs classically: the attack
reads the submitted Hamiltonian *before* any anneal, so no QPU or cloud access
is required.

## Repository layout

```
src/mosaic_q/            core library
  embedding/           minor-embedding onto public hardware topologies
  attack/              chain recovery + coefficient de-aggregation
  metrics/             recovery metrics (adjusted mutual information, partition scores)
  data/                hardware topology / defect metadata
experiments/
  inversion1_defense/  learned chain recovery (EdgeStateGNN); defense sweeps
  inversion2_neural/   per-application semantic un-encoder; full composed pipeline
  portfolio/           portfolio-optimization encoding + decoding
  image_seg/           grid image-segmentation encoding + decoding
configs/               experiment configurations
tests/                 unit tests
```

Trained model checkpoints are included under `experiments/*/models/`.

## Setup

Requires Python >= 3.12.

```
python -m venv .venv && source .venv/bin/activate
pip install -e .            # installs the `mosaic_q` package and dependencies
```

## Reproducing

All datasets are generated deterministically from seeds by the code; no external
download is required.

Full composed attack (inversion 1 -> inversion 2) on held-out instances:

```
python -m experiments.inversion2_neural.pipeline --heldout --seeds 5
```

Value-level defense sweep (chain recovery vs. coefficient noise, with the
0-QPU chain-break proxy):

```
python -m experiments.inversion1_defense.defense1_sweep \
    --model models/attack_v3_universal/model.pt
```

Architecture-model coverage across all (application, defense) cells:

```
python -m experiments.inversion1_defense.coverage_eval \
    --model models/attack_v3_universal/model.pt --out runs/coverage.json
```

## Tests

```
python -m pytest
```
