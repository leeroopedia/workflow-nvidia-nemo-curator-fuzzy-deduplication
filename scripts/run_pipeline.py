#!/usr/bin/env python3
"""
Run the NVIDIA NeMo Curator Fuzzy Deduplication pipeline.

Detects and removes near-duplicate text documents from a dataset
using MinHash-based Locality-Sensitive Hashing with GPU-accelerated
connected component analysis.

Usage:
    python scripts/run_pipeline.py --config config/default.yaml
    python scripts/run_pipeline.py --input-path ./data --output-path ./output
    python scripts/run_pipeline.py --help

Examples:
    # Run with default configuration
    python scripts/run_pipeline.py --config config/default.yaml

    # Override input/output paths via CLI
    python scripts/run_pipeline.py \\
        --config config/default.yaml \\
        --input-path /data/documents \\
        --output-path /data/dedup_output \\
        --cache-path /tmp/dedup_cache

    # Custom MinHash + LSH parameters
    python scripts/run_pipeline.py \\
        --config config/default.yaml \\
        --char-ngrams 30 \\
        --num-bands 25 \\
        --minhashes-per-band 10
"""

import argparse
import logging
import sys
from pathlib import Path

# Setup logging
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
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )

    # I/O overrides
    io_group = parser.add_argument_group("I/O overrides")
    io_group.add_argument(
        "--input-path",
        type=str,
        default=None,
        help="Path to input dataset directory (overrides config)",
    )
    io_group.add_argument(
        "--input-filetype",
        type=str,
        choices=["jsonl", "parquet"],
        default=None,
        help="Input file format (overrides config)",
    )
    io_group.add_argument(
        "--text-field",
        type=str,
        default=None,
        help="Name of the text column (overrides config)",
    )
    io_group.add_argument(
        "--cache-path",
        type=str,
        default=None,
        help="Directory for intermediate artifacts (overrides config)",
    )
    io_group.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Directory for output duplicate IDs (overrides config)",
    )

    # Algorithm overrides
    algo_group = parser.add_argument_group("Algorithm overrides")
    algo_group.add_argument(
        "--char-ngrams",
        type=int,
        default=None,
        help="Character n-gram shingle width (overrides config)",
    )
    algo_group.add_argument(
        "--num-bands",
        type=int,
        default=None,
        help="Number of LSH bands (overrides config)",
    )
    algo_group.add_argument(
        "--minhashes-per-band",
        type=int,
        default=None,
        help="Hash values per LSH band (overrides config)",
    )
    algo_group.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for minhash permutations (overrides config)",
    )
    algo_group.add_argument(
        "--use-64bit-hash",
        action="store_true",
        default=None,
        help="Use 64-bit hash functions (overrides config)",
    )
    algo_group.add_argument(
        "--bands-per-iteration",
        type=int,
        default=None,
        help="LSH bands per shuffle iteration (overrides config)",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Add project root to path for imports
    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))

    from src.pipeline import run_pipeline
    from src.utils.config import load_config

    # Load config
    logger.info(f"Loading configuration from {args.config}")
    config = load_config(args.config)

    # Apply CLI overrides
    if args.input_path is not None:
        config.io.input_path = args.input_path
    if args.input_filetype is not None:
        config.io.input_filetype = args.input_filetype
    if args.text_field is not None:
        config.io.text_field = args.text_field
    if args.cache_path is not None:
        config.io.cache_path = args.cache_path
    if args.output_path is not None:
        config.io.output_path = args.output_path
    if args.char_ngrams is not None:
        config.minhash.char_ngrams = args.char_ngrams
    if args.num_bands is not None:
        config.lsh.num_bands = args.num_bands
    if args.minhashes_per_band is not None:
        config.lsh.minhashes_per_band = args.minhashes_per_band
    if args.seed is not None:
        config.minhash.seed = args.seed
    if args.use_64bit_hash is not None:
        config.minhash.use_64bit_hash = args.use_64bit_hash
    if args.bands_per_iteration is not None:
        config.lsh.bands_per_iteration = args.bands_per_iteration

    # Validate after overrides
    config.validate()

    # Run pipeline
    result = run_pipeline(config)

    logger.info("=" * 60)
    logger.info("Pipeline Summary")
    logger.info("=" * 60)
    logger.info(f"  Total time:           {result.total_time:.2f}s")
    logger.info(f"  MinHash time:         {result.minhash_time:.2f}s")
    logger.info(f"  LSH time:             {result.lsh_time:.2f}s")
    logger.info(f"  Connected Comp. time: {result.connected_components_time:.2f}s")
    logger.info(f"  Duplicates found:     {result.num_duplicates}")
    logger.info(f"  Output path:          {result.output_path}")
    logger.info(f"  ID generator:         {result.id_generator_path}")
    logger.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
