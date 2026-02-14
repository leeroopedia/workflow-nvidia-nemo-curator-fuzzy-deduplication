"""Connected components stage.

Computes weakly connected components on the duplicate-candidate graph
using GPU-accelerated graph algorithms (pylibcugraph + RAFT NCCL).
Each connected component represents a cluster of near-duplicate documents.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


def find_connected_components(
    output_path: str,
    read_kwargs: dict[str, Any] | None = None,
    write_kwargs: dict[str, Any] | None = None,
) -> "ConnectedComponentsStage":
    """Create a connected components stage.

    Configures a ConnectedComponentsStage that reads edge-list data,
    builds a GPU graph, and computes weakly connected components using
    pylibcugraph with multi-GPU RAFT NCCL communications.

    Args:
        output_path: Base directory for writing component assignments.
        read_kwargs: Additional keyword arguments for reading.
        write_kwargs: Additional keyword arguments for writing.

    Returns:
        Configured ConnectedComponentsStage instance.

    Example:
        >>> stage = find_connected_components(output_path="./cache")
    """
    from nemo_curator.stages.deduplication.fuzzy.connected_components import (
        ConnectedComponentsStage,
    )

    return ConnectedComponentsStage(
        output_path=output_path,
        read_kwargs=read_kwargs,
        write_kwargs=write_kwargs,
    )
