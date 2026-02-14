# NVIDIA NeMo Curator: Fuzzy Deduplication

> GPU-accelerated near-duplicate detection for text datasets using MinHash + Locality-Sensitive Hashing.

## Overview

### What is this?

This workflow removes near-duplicate documents from large text datasets. It uses a fingerprinting technique called MinHash combined with Locality-Sensitive Hashing (LSH) to efficiently find documents that are similar but not identical -- for example, web pages that have been slightly reformatted or partially modified.

### Why use this?

Web-crawled text datasets often contain many near-duplicate documents even after exact deduplication. These duplicates waste compute during model training and can skew data distributions. Manually comparing every document pair is computationally infeasible at scale. This workflow uses probabilistic hashing to reduce the comparison space, then GPU-accelerated graph algorithms to cluster duplicates -- making it practical to deduplicate billions of documents.

### When to use this?

Use this workflow when you have a text dataset (JSONL or Parquet) and need to identify near-duplicate documents that share similar but not identical content. This is the standard approach after exact deduplication for:

- Web-crawled text corpora (Common Crawl, etc.)
- Aggregated document collections with overlapping sources
- Any large text dataset where data quality matters for downstream training

**Example use cases:**
- Cleaning web-crawl data before LLM pre-training
- Deduplicating merged document collections from multiple sources
- Preparing high-quality fine-tuning datasets
- Quality filtering pipelines where near-duplicates inflate metrics

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA 12.x support
- NVIDIA RAPIDS libraries (cuDF, cuPy, pylibcugraph)
- Ray for distributed execution
- At least 16 GB GPU memory recommended

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-nvidia-nemo-curator-fuzzy-deduplication.git
cd workflow-nvidia-nemo-curator-fuzzy-deduplication
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run with default configuration
python scripts/run_pipeline.py --config config/default.yaml

# Specify input and output paths
python scripts/run_pipeline.py \
    --config config/default.yaml \
    --input-path /data/documents \
    --output-path /data/dedup_output \
    --cache-path /tmp/dedup_cache

# Inspect results after pipeline completes
python scripts/inspect_results.py --output-path /data/dedup_output --show-sample 10
```

---

## Project Structure

```
workflow-nvidia-nemo-curator-fuzzy-deduplication/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Pipeline configuration (all parameters)
├── src/
│   ├── __init__.py
│   ├── pipeline.py               # Pipeline orchestrator
│   ├── stages/                   # Individual pipeline stages
│   │   ├── __init__.py
│   │   ├── file_partitioning.py  # Step 1: File discovery and grouping
│   │   ├── minhash.py            # Step 2: MinHash signature computation
│   │   ├── lsh.py                # Step 3: Locality-Sensitive Hashing
│   │   ├── buckets_to_edges.py   # Step 4: Graph edge construction
│   │   ├── connected_components.py # Step 5: GPU graph clustering
│   │   └── identify_duplicates.py  # Step 6: Removal ID generation
│   └── utils/
│       ├── __init__.py
│       └── config.py             # Configuration loading and validation
├── scripts/
│   ├── run_pipeline.py           # Main entry point
│   └── inspect_results.py        # Result inspection utility
└── tests/
    ├── __init__.py
    └── test_config.py            # Configuration tests
```

**Why this structure?** This is a data processing pipeline, so the code is organized by processing stage. Each stage in `src/stages/` corresponds to one step in the pipeline, making it easy to understand the data flow. The `scripts/` directory provides clear entry points, and `config/` externalizes all tunable parameters.

---

## Configuration

All pipeline parameters are controlled via `config/default.yaml`. CLI arguments can override any config value.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `io.input_path` | Directory containing input dataset files | `./data/input` |
| `io.input_filetype` | Input format: `"jsonl"` or `"parquet"` | `"parquet"` |
| `io.text_field` | Name of the text column in the dataset | `"text"` |
| `io.cache_path` | Directory for intermediate pipeline artifacts | `./cache` |
| `io.output_path` | Directory for final duplicate ID output | `./output` |
| `minhash.char_ngrams` | Character n-gram shingle width (>= 20 recommended) | `24` |
| `minhash.seed` | Random seed for reproducible hashing | `42` |
| `minhash.use_64bit_hash` | Use 64-bit hashes for very large datasets | `false` |
| `lsh.num_bands` | Number of LSH bands (more = higher recall) | `20` |
| `lsh.minhashes_per_band` | Hashes per band (more = higher precision) | `13` |
| `lsh.bands_per_iteration` | Bands per shuffle iteration (memory tradeoff) | `5` |

### Tuning the Similarity Threshold

The effective similarity threshold is controlled by `num_bands` and `minhashes_per_band`:

- **Total hashes** = `num_bands` x `minhashes_per_band` (default: 20 x 13 = 260)
- **Higher `num_bands`**: Increases recall (finds more duplicates), may increase false positives
- **Higher `minhashes_per_band`**: Increases precision (fewer false positives), may miss some duplicates
- **`char_ngrams` >= 20**: Recommended to limit false positive rate to under ~5%

---

## Detailed Usage

### Step-by-Step Pipeline Flow

The pipeline executes six stages sequentially:

1. **File Partitioning** -- Discovers input files and groups them into balanced partitions (by byte-size) for parallel processing across Ray workers.

2. **MinHash Signature Computation** -- Reads each document, extracts character n-gram shingles (default width: 24), and computes a MinHash signature using GPU-accelerated hashing via RAPIDS cuDF. Each document receives a globally unique ID.

3. **Locality-Sensitive Hashing** -- Divides MinHash signatures into bands and hashes each band to produce bucket assignments. Documents sharing any bucket are candidate near-duplicates. Processes bands in configurable iterations to manage GPU memory.

4. **Buckets to Edges** -- Converts bucket membership into a graph edge list. Each pair of document IDs sharing a bucket becomes an edge via `itertools.pairwise()`.

5. **Connected Components** -- Computes weakly connected components on the edge graph using GPU-accelerated algorithms (pylibcugraph with RAFT NCCL for multi-GPU). Each component is a cluster of near-duplicates.

6. **Duplicate Identification** -- Selects one representative per component and outputs the IDs of all other documents for removal. Results are written as Parquet files.

### Advanced Options

```bash
# Use 64-bit hashing for datasets with billions of documents
python scripts/run_pipeline.py --config config/default.yaml --use-64bit-hash

# Increase recall with more LSH bands
python scripts/run_pipeline.py --config config/default.yaml --num-bands 30

# Reduce memory pressure by processing fewer bands per iteration
python scripts/run_pipeline.py --config config/default.yaml --bands-per-iteration 2

# Use JSONL input files
python scripts/run_pipeline.py \
    --config config/default.yaml \
    --input-filetype jsonl \
    --input-path ./data/jsonl_docs
```

### Output Files

After pipeline completion, the output directory contains:

```
output/
├── FuzzyDuplicateIds/          # Parquet files with document IDs to remove
│   ├── part.0.parquet
│   ├── part.1.parquet
│   └── ...
└── fuzzy_id_generator.json     # Mapping of original IDs to internal integer IDs
```

The `FuzzyDuplicateIds/` parquet files contain a single column (`_curator_dedup_id`) listing the integer IDs of documents to remove. Use the `fuzzy_id_generator.json` mapping to resolve these back to original document identifiers.

### Applying Removal

To physically remove duplicates from your dataset, use NeMo Curator's `TextDuplicatesRemovalWorkflow`:

```python
from nemo_curator.stages.text.deduplication.removal_workflow import TextDuplicatesRemovalWorkflow

removal = TextDuplicatesRemovalWorkflow(
    input_path="./data/input",
    ids_to_remove_path="./output/FuzzyDuplicateIds",
    output_path="./data/deduplicated",
)
removal.run()
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project follows PEP 8 conventions with type hints on all function signatures.

---

## References

- [NVIDIA NeMo Curator Repository](https://github.com/NVIDIA/NeMo-Curator)
- [NeMo Curator Documentation](https://docs.nvidia.com/nemo-framework/user-guide/latest/datacuration/index.html)
- [MinHash (Wikipedia)](https://en.wikipedia.org/wiki/MinHash)
- [Locality-Sensitive Hashing (Wikipedia)](https://en.wikipedia.org/wiki/Locality-sensitive_hashing)
- Broder, A. Z. (1997). "On the resemblance and containment of documents." *Compression and Complexity of Sequences.*

---

## License

This project is licensed under the Apache License 2.0. See the [NVIDIA NeMo Curator repository](https://github.com/NVIDIA/NeMo-Curator) for the original source license.
