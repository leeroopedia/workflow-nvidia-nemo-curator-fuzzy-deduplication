"""Buckets-to-edges conversion stage.

Transforms LSH bucket membership into a graph edge list. Each pair
of document IDs sharing a bucket becomes an edge, forming the
duplicate-candidate graph for connected component analysis.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


def convert_buckets_to_edges(
    output_path: str,
    read_kwargs: dict[str, Any] | None = None,
    write_kwargs: dict[str, Any] | None = None,
) -> "BucketsToEdgesStage":
    """Create a buckets-to-edges conversion stage.

    Configures a BucketsToEdgesStage that reads LSH bucket assignments
    and generates pairwise edges between documents sharing the same
    bucket using itertools.pairwise().

    Args:
        output_path: Base directory for writing edge-list output.
        read_kwargs: Additional keyword arguments for reading.
        write_kwargs: Additional keyword arguments for writing.

    Returns:
        Configured BucketsToEdgesStage instance.

    Example:
        >>> stage = convert_buckets_to_edges(output_path="./cache")
    """
    from nemo_curator.stages.deduplication.fuzzy.buckets_to_edges import (
        BucketsToEdgesStage,
    )

    return BucketsToEdgesStage(
        output_path=output_path,
        read_kwargs=read_kwargs,
        write_kwargs=write_kwargs,
    )
