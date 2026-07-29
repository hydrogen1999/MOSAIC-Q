from __future__ import annotations

import argparse
from pathlib import Path

from chisel.config import load_config
from chisel.logging_setup import setup_logging
from chisel.manifest import RunManifest
from chisel.seeding import set_global_seed

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chisel.run", description="CHISEL experiment runner")
    parser.add_argument("--config", type=Path, required=True, help="Path to a YAML config")
    parser.add_argument("--seed", type=int, default=0, help="Global random seed")
    parser.add_argument(
        "--results-dir", type=Path, default=Path("results"), help="Where run outputs go"
    )
    args = parser.parse_args(argv)

    logger = setup_logging()
    config = load_config(args.config)
    set_global_seed(args.seed)
    manifest = RunManifest.create(config=config, seed=args.seed)
    path = manifest.write(args.results_dir)
    logger.info("run_id=%s wrote manifest to %s", manifest.run_id, path)

    experiment = str(config.get("experiment", "smoke"))
    if experiment == "rq1_sweep":
        from chisel.eval.sweep import run_sweep_from_config

        stats = run_sweep_from_config(config, args.results_dir / manifest.run_id)
        logger.info("rq1_sweep finished: %s", stats)
    else:
        logger.info("no experiment dispatch for %r; manifest-only run", experiment)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
