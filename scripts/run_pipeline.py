"""
Runs the entire pipeline end-to-end: split -> train/compare/tune -> save
production model + threshold. Equivalent to running the individual
modules yourself, but convenient for CI/CD and Docker.

Usage:
    python scripts/run_pipeline.py            # full run
    python scripts/run_pipeline.py --quick     # smoke test (CI-friendly)
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data.preprocess import run_split_pipeline
from src.models.train import run_experiment

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(quick: bool):
    logger.info("Step 1/2: splitting raw data...")
    run_split_pipeline()

    logger.info("Step 2/2: training, comparing, and tuning models...")
    run_experiment(quick=quick)

    logger.info("Pipeline complete. Production model saved to models/best_model.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    main(quick=args.quick)
