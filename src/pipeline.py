"""Fuzzy deduplication pipeline orchestrator.

Orchestrates the end-to-end MinHash + LSH fuzzy deduplication workflow
using NVIDIA NeMo Curator's FuzzyDeduplicationWorkflow. This module
provides a high-level interface that accepts a PipelineConfig and
manages the full execution lifecycle.
"""

import logging
from dataclasses import dataclass
from typing import Any

from src.utils.config import PipelineConfig

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Result of a fuzzy deduplication pipeline run.

    Attributes:
        total_time: Total wall-clock time in seconds.
        minhash_time: Time spent in the MinHash stage.
        lsh_time: Time spent in the LSH stage.
        connected_components_time: Time spent in connected components.
        num_duplicates: Number of duplicate documents identified.
        id_generator_path: Path to the saved ID generator mapping.
        output_path: Path to the duplicate ID files.
    """

    total_time: float = 0.0
    minhash_time: float = 0.0
    lsh_time: float = 0.0
    connected_components_time: float = 0.0
    num_duplicates: int = 0
    id_generator_path: str = ""
    output_path: str = ""


def run_pipeline(config: PipelineConfig) -> PipelineResult:
    """Run the fuzzy deduplication pipeline.

    Executes the full MinHash + LSH deduplication workflow:
    1. File partitioning -- discover and group input files
    2. MinHash signature computation -- GPU-accelerated shingling
    3. Locality-Sensitive Hashing -- candidate pair generation
    4. Buckets to edges -- graph construction
    5. Connected components -- GPU graph clustering
    6. Duplicate identification -- generate removal IDs

    Args:
        config: Pipeline configuration object.

    Returns:
        PipelineResult with timing and duplicate count information.

    Raises:
        RuntimeError: If the pipeline encounters an unrecoverable error.

    Example:
        >>> from src.utils.config import load_config
        >>> config = load_config("config/default.yaml")
        >>> result = run_pipeline(config)
        >>> print(f"Found {result.num_duplicates} duplicates in {result.total_time:.1f}s")
    """
    from nemo_curator.stages.deduplication.fuzzy.workflow import (
        FuzzyDeduplicationWorkflow,
    )

    logger.info("Initializing fuzzy deduplication pipeline")
    logger.info(
        f"  MinHash: char_ngrams={config.minhash.char_ngrams}, "
        f"num_hashes={config.num_hashes}, seed={config.minhash.seed}"
    )
    logger.info(
        f"  LSH: num_bands={config.lsh.num_bands}, "
        f"minhashes_per_band={config.lsh.minhashes_per_band}, "
        f"bands_per_iteration={config.lsh.bands_per_iteration}"
    )
    logger.info(f"  Input: {config.io.input_path} ({config.io.input_filetype})")
    logger.info(f"  Cache: {config.io.cache_path}")
    logger.info(f"  Output: {config.io.output_path}")

    workflow = FuzzyDeduplicationWorkflow(
        cache_path=config.io.cache_path,
        output_path=config.io.output_path,
        input_path=config.io.input_path,
        input_filetype=config.io.input_filetype,
        input_blocksize=config.io.input_blocksize,
        input_file_extensions=config.io.input_file_extensions,
        text_field=config.io.text_field,
        seed=config.minhash.seed,
        char_ngrams=config.minhash.char_ngrams,
        num_bands=config.lsh.num_bands,
        minhashes_per_band=config.lsh.minhashes_per_band,
        use_64_bit_hash=config.minhash.use_64bit_hash,
        bands_per_iteration=config.lsh.bands_per_iteration,
        env_vars=config.executor.env_vars,
    )

    logger.info("Starting fuzzy deduplication workflow...")
    workflow_result = workflow.run()

    metadata = workflow_result.metadata
    result = PipelineResult(
        total_time=metadata.get("total_time", 0.0),
        minhash_time=metadata.get("minhash_time", 0.0),
        lsh_time=metadata.get("lsh_time", 0.0),
        connected_components_time=metadata.get("connected_components_pipeline_time", 0.0),
        num_duplicates=metadata.get("num_duplicates", 0),
        id_generator_path=metadata.get("id_generator_path", ""),
        output_path=config.io.output_path,
    )

    logger.info(f"Pipeline completed in {result.total_time:.2f}s")
    logger.info(f"  MinHash: {result.minhash_time:.2f}s")
    logger.info(f"  LSH: {result.lsh_time:.2f}s")
    logger.info(f"  Connected Components: {result.connected_components_time:.2f}s")
    logger.info(f"  Duplicates found: {result.num_duplicates}")

    return result
