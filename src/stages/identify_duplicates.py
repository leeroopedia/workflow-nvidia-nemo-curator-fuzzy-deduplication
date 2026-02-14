"""Duplicate identification stage.

Generates the final list of document IDs to remove based on
connected component membership. Keeps one representative document
per component and marks all others for removal.
"""

import logging
from typing import Any, Literal

logger = logging.getLogger(__name__)


def identify_duplicates(
    output_path: str,
    read_kwargs: dict[str, Any] | None = None,
    write_kwargs: dict[str, Any] | None = None,
    rmm_pool_size: int | Literal["auto"] | None = "auto",
    spill_memory_limit: int | Literal["auto"] | None = "auto",
) -> "IdentifyDuplicatesStage":
    """Create a duplicate identification stage.

    Configures an IdentifyDuplicatesStage that reads connected component
    assignments and selects which documents to keep (one per component)
    and which to remove (all others).

    Args:
        output_path: Directory for writing removal ID parquet files.
        read_kwargs: Additional keyword arguments for reading.
        write_kwargs: Additional keyword arguments for writing.
        rmm_pool_size: GPU memory pool size. "auto" = 90% of free GPU memory.
        spill_memory_limit: Device memory spill limit. "auto" = 80% of pool.

    Returns:
        Configured IdentifyDuplicatesStage instance.

    Example:
        >>> stage = identify_duplicates(output_path="./output")
    """
    from nemo_curator.stages.deduplication.fuzzy.identify_duplicates import (
        IdentifyDuplicatesStage,
    )

    return IdentifyDuplicatesStage(
        output_path=output_path,
        read_kwargs=read_kwargs,
        write_kwargs=write_kwargs,
        rmm_pool_size=rmm_pool_size,
        spill_memory_limit=spill_memory_limit,
    )
