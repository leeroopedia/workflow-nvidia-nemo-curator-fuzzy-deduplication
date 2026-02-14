"""Locality-Sensitive Hashing (LSH) stage.

Groups documents into candidate duplicate buckets by hashing
bands of their MinHash signatures. Documents sharing any bucket
across bands are candidate near-duplicates.
"""

import logging
from typing import Any, Literal

logger = logging.getLogger(__name__)


def perform_lsh(
    num_bands: int,
    minhashes_per_band: int,
    output_path: str,
    bands_per_iteration: int = 5,
    read_kwargs: dict[str, Any] | None = None,
    write_kwargs: dict[str, Any] | None = None,
    rmm_pool_size: int | Literal["auto"] | None = "auto",
    spill_memory_limit: int | Literal["auto"] | None = "auto",
) -> "LSHStage":
    """Create an LSH stage for candidate pair generation.

    Configures an LSHStage that reads MinHash signatures, divides them
    into bands, and hashes each band to produce bucket assignments.
    Documents sharing the same bucket in any band are candidate duplicates.

    Args:
        num_bands: Number of LSH bands. More bands increase recall.
        minhashes_per_band: Number of hash values per band. More hashes
            per band increase precision.
        output_path: Base directory for writing LSH bucket output.
        bands_per_iteration: Bands processed per shuffle iteration.
            Higher values use more memory but fewer iterations.
        read_kwargs: Additional keyword arguments for reading.
        write_kwargs: Additional keyword arguments for writing.
        rmm_pool_size: GPU memory pool size. "auto" = 90% of free GPU memory.
        spill_memory_limit: Device memory spill limit. "auto" = 80% of pool.

    Returns:
        Configured LSHStage instance.

    Example:
        >>> stage = perform_lsh(num_bands=20, minhashes_per_band=13, output_path="./cache")
    """
    from nemo_curator.stages.deduplication.fuzzy.lsh.stage import LSHStage

    return LSHStage(
        num_bands=num_bands,
        minhashes_per_band=minhashes_per_band,
        output_path=output_path,
        bands_per_iteration=bands_per_iteration,
        read_kwargs=read_kwargs,
        write_kwargs=write_kwargs,
        rmm_pool_size=rmm_pool_size,
        spill_memory_limit=spill_memory_limit,
    )
