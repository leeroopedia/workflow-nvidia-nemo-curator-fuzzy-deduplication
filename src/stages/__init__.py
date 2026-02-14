"""Pipeline stages for fuzzy deduplication."""

from src.stages.file_partitioning import partition_files
from src.stages.minhash import compute_minhashes
from src.stages.lsh import perform_lsh
from src.stages.buckets_to_edges import convert_buckets_to_edges
from src.stages.connected_components import find_connected_components
from src.stages.identify_duplicates import identify_duplicates

__all__ = [
    "partition_files",
    "compute_minhashes",
    "perform_lsh",
    "convert_buckets_to_edges",
    "find_connected_components",
    "identify_duplicates",
]
