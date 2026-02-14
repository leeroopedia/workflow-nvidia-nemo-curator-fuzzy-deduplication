"""File partitioning stage for the fuzzy deduplication pipeline.

Discovers input dataset files and groups them into balanced partitions
for parallel processing across Ray workers.
"""

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def partition_files(
    input_path: str,
    blocksize: str = "1GiB",
    file_extensions: list[str] | None = None,
) -> list[list[str]]:
    """Discover and partition input files into balanced groups.

    Scans the input path for dataset files, computes sizes, and creates
    balanced file groups suitable for parallel processing.

    Args:
        input_path: Path to directory containing input dataset files.
        blocksize: Target byte-size per partition (e.g., "1GiB", "512MiB").
        file_extensions: Whitelist of file extensions to include.
            Defaults to [".jsonl", ".json", ".parquet"].

    Returns:
        List of file groups, where each group is a list of file paths.

    Example:
        >>> groups = partition_files("./data/input", blocksize="512MiB")
        >>> print(f"Created {len(groups)} file groups")
    """
    from nemo_curator.stages.file_partitioning import FilePartitioningStage
    from nemo_curator.tasks import _EmptyTask

    stage = FilePartitioningStage(
        file_paths=input_path,
        blocksize=blocksize,
        file_extensions=file_extensions,
    )

    tasks = stage.process(_EmptyTask())
    logger.info(f"Partitioned files into {len(tasks)} groups")
    return [task.data for task in tasks]
