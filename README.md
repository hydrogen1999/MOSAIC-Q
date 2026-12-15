# MOSAIC-Q

**MOSAIC-Q: Hardware-Aware Inference Attacks on Optimization Instances in Quantum Clouds**

Thinh Nguyen-Cong and Thang N. Dinh · Virginia Commonwealth University · AAAI 2027

[Download datasets](https://github.com/hydrogen1999/MOSAIC-Q/releases/tag/datasets-v1) · [Data and reproducibility guide](DATASETS.md) · [SHA-256 manifest](scripts/datasets.json)

MOSAIC-Q studies what a quantum cloud provider can infer from a compiled Ising problem before any annealing takes place. The first stage estimates chains of physical qubits and reconstructs a logical optimization problem. The second stage studies application-level structure in portfolios and image segmentation. The experiments also cover MaxCut, maximum independent set, embedding choices, and six defense families.

The saved experiments can be scored offline. The QPU archive contains measurements from a separate hardware study of solution quality. **No cloud credentials or paid QPU calls are needed for the commands below.**

## Quick start

Use Python 3.12 on Linux or macOS. Run commands from the repository root. The downloader uses curl and checks SHA-256 before extracting files.

```bash
git clone https://github.com/hydrogen1999/MOSAIC-Q.git
cd MOSAIC-Q
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
```

For closer numerical agreement with the recorded Linux runs, use `python -m pip install -c requirements-reference.txt -e '.[test]'` in a fresh environment. The [reference versions](requirements-reference.txt) cover the main numerical and solver libraries.

## Verify a hardware result

Download the QPU archive alone (about 1 MB). The audit reconstructs physical energies, decodes chains, enumerates the logical states for each 16-variable instance and compares the resulting statistics with the saved values.

```bash
python scripts/download_data.py qpu
python scripts/audit_qpu.py --run results/qpu --out artifacts/qpu-audit
```

The expected result in `artifacts/qpu-audit/audit.json` is `PASS` for 40 configurations, 80 submissions and 40,000 reads. Run the audit with Python assertions enabled. Its inputs use local sample identifiers in place of provider problem IDs.

## Recompute the scores from saved predictions

```bash
python scripts/download_data.py strict-inference evaluation
python -m experiments.strict_inference.score --data results/strict_inference
python -m experiments.evaluation.score --data results/evaluation
```

The first command after the download scores 240 predictions on 120 paired test cases using two checkpoint sets. The second scores 846 predictions across scaling, embedding settings and image studies. Each scoring command rewrites the corresponding summary JSON and CSV in its data directory. See the [guide](DATASETS.md) for the output paths, how to preserve the originals and how to rerun inference.

## Code map

| Directory | Contents |
| --- | --- |
| [src/mosaic_q](src/mosaic_q) | Problem generators, hardware topology, embedding, chain inference and metrics |
| [experiments/inversion1_defense](experiments/inversion1_defense) | Chain recovery, training, architecture comparisons and defense sweeps |
| [experiments/inversion2_neural](experiments/inversion2_neural) | Semantic grouping, neural and tree decoders, and original checkpoints |
| [experiments/strict_inference](experiments/strict_inference) | Separate observation generation, prediction, controls and scoring |
| [experiments/evaluation](experiments/evaluation) | Scaling, compiler settings, image layout, ablations and QPU evaluation |
| [experiments/portfolio](experiments/portfolio) and [experiments/image_seg](experiments/image_seg) | Application-specific generators and evaluation |
| [scripts](scripts) | Verified downloads, offline QPU audit and plotting helpers |

The repository includes the main checkpoints. The [versioned release](https://github.com/hydrogen1999/MOSAIC-Q/releases/tag/datasets-v1) holds the larger data files, additional weights, predictions and measurement records. Use only trusted checkpoints when loading PyTorch or joblib files.

## Citation

```bibtex
@inproceedings{nguyencong2027mosaicq,
  title = {{MOSAIC-Q}: Hardware-Aware Inference Attacks on Optimization Instances in Quantum Clouds},
  author = {Nguyen-Cong, Thinh and Dinh, Thang N.},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```
