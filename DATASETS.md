# MOSAIC-Q research data

The [datasets-v1 release](https://github.com/hydrogen1999/MOSAIC-Q/releases/tag/datasets-v1) contains seven archives. Each archive extracts into project-relative paths. You can request any combination of groups.

```bash
python scripts/download_data.py data-v4 qpu
```

| Group | What it contains | Location after extraction |
| --- | --- | --- |
| `data-v4` | 8,000 graph examples from 320 embedding IDs, with clean and D1–D6 conditions | `experiments/inversion1_defense/data_v4/` |
| `data-v2` | 3,536 earlier examples from 272 embedding IDs under clean and D1–D3 conditions | `experiments/inversion1_defense/data_v2/` |
| `data-big` | 468 grid segmentation examples from 36 embedding IDs | `experiments/inversion1_defense/data_big/` |
| `strict-inference` | 480 observations with evaluation labels, 240 test predictions and matching controls | `results/strict_inference/` |
| `evaluation` | 846 observations with labels and predictions, generation records, 18 ablation checkpoints and memory probes | `results/evaluation/` |
| `qpu` | MaxCut and maximum independent set hardware samples, logical problems, embeddings, compiled coefficients and pooled metrics | `results/qpu/` |
| `runs` | Earlier defense sweeps, decoder experiments, plotting data, additional checks and weights | `experiments/*/runs/`, `experiments/inversion2_neural/figs/`, `vendor/results/`, `results/additional_checks/` |
| `photos` | 12 original [OpenCV sample images](https://github.com/opencv/opencv/tree/4.x/samples/data) fetched from upstream and checked against the experiment inputs | `results/evaluation/photos/` |

The seven archives total about 151.5 MB compressed. `python scripts/download_data.py all` also retrieves the photographs. The [photo manifest](scripts/opencv_samples.json) lists each source URL and checksum. The saved evaluation scores can be recomputed without downloading photographs.

## Download options

Use `--dest DIRECTORY` to extract into a separate workspace. The downloader leaves matching files in place and stops if a destination file differs. To work offline, save the desired assets from the release to a directory and pass `--source-dir DIRECTORY`. Both modes check the [versioned archive hashes](scripts/datasets.json). A plain-text `SHA256SUMS` is also available with the release.

## Interpreting the graph datasets

Each graph dataset has a `manifest.json` and one `<name>.npz` per record. The arrays are `node_feat`, `edges`, `edge_feat`, `edge_label` and `chain_id`. Each row of `edges` indexes two nodes. The edge label indicates whether those nodes share a logical chain. Use the embedding ID to group variants when splitting the data. The three archives represent different experiment versions and may share base instances.

```bash
python scripts/download_data.py data-v4
python -m experiments.inversion1_defense.verify_data data_v4
```

**D6 limitation.** The verifier flags 1,467 true chain edges in 507 of the 1,280 physical-decoy examples in `data_v4`. Decoys can invalidate the structural exclusion rule in edge feature column 3 (zero-based), so hard exclusion can split a true chain. The warning is expected for these records. The released labels and features preserve the original experiments. The same check finds zero such conflicts in `data_v2` and `data_big`.

## Strict inference and scoring

The 480 cases comprise 288 training, 72 validation and 120 test observations across portfolios, complete-graph image segmentation and grid image segmentation. Each base instance has four conditions. Seeds 1000–1023 are used for training, 2000–2005 for validation and 7000–7009 for testing.

Inference reads compiled observations and checkpoints. The `truth/` and `controls/` trees support evaluation. The `frozen` and `repaired` names identify two diagnostic checkpoint sets. Their results should be interpreted within this paired experiment. An observation may contribute to multiple scoring rows. The strict, legacy and oracle arms have different input assumptions.

Run both sets on a fresh copy to preserve the released predictions. The scoring step below uses the archived controls.

```bash
python scripts/download_data.py strict-inference --dest artifacts/replay
DATA=artifacts/replay/results/strict_inference
python -m experiments.strict_inference.predict --data "$DATA" --model-set repaired
python -m experiments.strict_inference.predict --data "$DATA" --model-set frozen
python -m experiments.strict_inference.score --data "$DATA"
```

The scorer writes `paired_results.json` and `paired_results.csv` with 1,040 rows. The reference Linux environment reproduced all 1,040 rows from fresh predictions. Changing the numerical libraries or CPU platform can change spectral layouts and assignments close to grouping thresholds. For a direct comparison of the scoring code, use the saved predictions and the [README commands](README.md#recompute-the-scores-from-saved-predictions).

## Extended evaluation

The `evaluation` bundle contains 450 scaling, 297 embedder, 48 image development and 51 image holdout predictions. The generation records retain four failed embeddings. The scoring outputs are `evaluation_results.json` and `evaluation_results.csv`, with 996 rows across the evaluated decoder arms. The ablation directory contains six architectures trained with three initializations each.

Group recovery, grid layout and reconstruction of unary costs are separate measurements. The photo-based visualizations use supplied colors. The predicted groups and grid layout alone do not provide the original RGB image.

## Hardware data

The hardware study paired two problem families, five seeds per family and four conditions. Each configuration has 400 initial reads and 600 additional reads. The pooled total is 1,000 reads per configuration. The 80 submissions are paired batches for 40 configurations. The archive contains no simulated jobs. The prediction step and hardware utility calculation use separate inputs.

Local sample references replace provider IDs. The public data omit account configuration, provider labels, private filesystem paths and operational logs. Hashes covering changed metadata were recomputed for distribution. Observations, numerical samples, energies and ground-truth labels are preserved. The [offline audit](scripts/audit_qpu.py) recomputes the hardware metrics from the released records. Use a separate directory for any new hardware run.
