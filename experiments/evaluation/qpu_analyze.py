"""Join utility samples with separately saved attacker predictions, by job ID."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from sklearn.metrics import adjusted_mutual_info_score
from .common import atomic_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    root = Path(args.data)
    pdir = root / "predictions/utility"
    manifest = json.loads((pdir / "manifest.json").read_text())
    if manifest["private_read_attempts"] != 0:
        raise RuntimeError("Private data entered attacker inference")
    rows = []
    for item in manifest["cases"]:
        cid = item["case_id"]
        path = pdir / f"{cid}.json"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
        pred = json.loads(path.read_text())
        job = json.loads((root / "jobs" / f"{cid}.json").read_text())
        result = root / "results" / f"{cid}.json"
        if not result.exists():
            continue
        utility = json.loads(result.read_text())
        q2v = {q: int(v) for v, qs in job["embedding"].items() for q in qs}
        owner = {q: i for i, cs in enumerate(pred["chains"]) for q in cs}
        qubits = sorted(q2v)
        if set(owner) != set(q2v):
            raise ValueError("Incomplete attacker output")
        row = {
            k: utility[k]
            for k in [
                "job_id",
                "instance_id",
                "backend",
                "is_qpu_data",
                "family",
                "size",
                "seed",
                "defense",
                "strength",
                "added_couplers",
                "solver_id",
            ]
        }
        row["chain_ami"] = float(
            adjusted_mutual_info_score([q2v[q] for q in qubits], [owner[q] for q in qubits])
        )
        row["attacker_output_coverage"] = 1.0
        row.update(
            {
                k: v
                for k, v in utility["quality"].items()
                if isinstance(v, (int, float, str)) or v is None
            }
        )
        rows.append(row)
    atomic_json(
        root / "joint_privacy_utility.json",
        {
            "rows": rows,
            "qpu_rows": sum(r["is_qpu_data"] for r in rows),
            "scope": "Predictions saved before client references are used for scoring; mock rows are not QPU evidence.",
        },
    )
    fields = sorted({k for r in rows for k in r})
    with (root / "joint_privacy_utility.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("JOINT_UTILITY_SCORED", len(rows), "rows; real QPU", sum(r["is_qpu_data"] for r in rows))


if __name__ == "__main__":
    main()
