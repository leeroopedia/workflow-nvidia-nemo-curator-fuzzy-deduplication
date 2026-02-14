#!/usr/bin/env python3
"""
Inspect fuzzy deduplication results.

Reads the output duplicate ID parquet files and provides summary
statistics about the deduplication results.

Usage:
    python scripts/inspect_results.py --output-path ./output
    python scripts/inspect_results.py --output-path ./output --show-sample 10
    python scripts/inspect_results.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Path to the pipeline output directory",
    )
    parser.add_argument(
        "--show-sample",
        type=int,
        default=0,
        help="Number of sample duplicate IDs to display (default: 0)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        import pyarrow.dataset as ds
    except ImportError:
        logger.error("pyarrow is required. Install with: pip install pyarrow")
        return 1

    output_path = Path(args.output_path)
    duplicate_ids_dir = output_path / "FuzzyDuplicateIds"
    id_generator_file = output_path / "fuzzy_id_generator.json"

    if not output_path.exists():
        logger.error(f"Output path does not exist: {output_path}")
        return 1

    # Read duplicate IDs
    if duplicate_ids_dir.exists():
        parquet_files = list(duplicate_ids_dir.glob("*.parquet"))
        if parquet_files:
            dataset = ds.dataset(duplicate_ids_dir, format="parquet")
            table = dataset.to_table()
            num_duplicates = len(table)

            logger.info(f"Duplicate ID files: {len(parquet_files)}")
            logger.info(f"Total duplicate IDs: {num_duplicates}")
            logger.info(f"Columns: {table.column_names}")

            if args.show_sample > 0 and num_duplicates > 0:
                sample_size = min(args.show_sample, num_duplicates)
                sample = table.slice(0, sample_size).to_pandas()
                logger.info(f"\nSample of {sample_size} duplicate IDs:")
                print(sample.to_string(index=False))
        else:
            logger.info("No duplicate ID parquet files found.")
    else:
        logger.warning(f"FuzzyDuplicateIds directory not found at {duplicate_ids_dir}")

    # Read ID generator mapping
    if id_generator_file.exists():
        with open(id_generator_file) as f:
            id_mapping = json.load(f)
        logger.info(f"\nID generator mapping: {len(id_mapping)} entries")
        if id_mapping:
            first_key = next(iter(id_mapping))
            logger.info(f"  Example: '{first_key}' -> {id_mapping[first_key]}")
    else:
        logger.info(f"No ID generator file found at {id_generator_file}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
