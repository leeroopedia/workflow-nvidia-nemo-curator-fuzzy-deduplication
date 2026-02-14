"""MinHash signature computation stage.

Computes MinHash signatures for each document using GPU-accelerated
character n-gram shingling. Each document receives a fixed-length
signature vector that captures its approximate content fingerprint.
"""

import logging
from typing import Any, Literal

logger = logging.getLogger(__name__)


def compute_minhashes(
    cache_path: str,
    text_field: str = "text",
    char_ngrams: int = 24,
    num_hashes: int = 260,
    seed: int = 42,
    use_64bit_hash: bool = False,
    read_format: Literal["jsonl", "parquet"] = "parquet",
    read_kwargs: dict[str, Any] | None = None,
    write_kwargs: dict[str, Any] | None = None,
) -> "MinHashStage":
    """Create a MinHash computation stage.

    Configures a MinHashStage that reads documents, extracts character
    n-gram shingles, and computes MinHash signatures using GPU acceleration
    via RAPIDS cuDF.

    Args:
        cache_path: Base directory for writing minhash output files.
        text_field: Name of the text column in input data.
        char_ngrams: Width of character n-gram shingles. Values >= 20
            are recommended to limit false positives.
        num_hashes: Total number of hash permutations (signature length).
            Computed as num_bands * minhashes_per_band in the full pipeline.
        seed: Random seed for reproducible minhash permutations.
        use_64bit_hash: Use 64-bit hashing to reduce collision probability
            for very large datasets.
        read_format: Format of input files ("jsonl" or "parquet").
        read_kwargs: Additional keyword arguments for reading input files.
        write_kwargs: Additional keyword arguments for writing output files.

    Returns:
        Configured MinHashStage instance.

    Example:
        >>> stage = compute_minhashes(
        ...     cache_path="./cache",
        ...     char_ngrams=24,
        ...     num_hashes=260,
        ... )
    """
    from nemo_curator.stages.deduplication.fuzzy.minhash import MinHashStage

    return MinHashStage(
        output_path=cache_path,
        text_field=text_field,
        char_ngrams=char_ngrams,
        num_hashes=num_hashes,
        seed=seed,
        use_64bit_hash=use_64bit_hash,
        read_format=read_format,
        read_kwargs=read_kwargs,
        write_kwargs=write_kwargs,
    )
