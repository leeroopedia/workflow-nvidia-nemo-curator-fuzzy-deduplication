"""Configuration loading and validation for the fuzzy deduplication pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass
class IOConfig:
    """I/O configuration for the pipeline."""

    input_path: str = "./data/input"
    input_filetype: Literal["jsonl", "parquet"] = "parquet"
    input_blocksize: str = "1GiB"
    input_file_extensions: list[str] | None = None
    text_field: str = "text"
    cache_path: str = "./cache"
    output_path: str = "./output"


@dataclass
class MinHashConfig:
    """MinHash stage configuration."""

    seed: int = 42
    char_ngrams: int = 24
    use_64bit_hash: bool = False


@dataclass
class LSHConfig:
    """LSH stage configuration."""

    num_bands: int = 20
    minhashes_per_band: int = 13
    bands_per_iteration: int = 5


@dataclass
class ExecutorConfig:
    """Ray executor configuration."""

    env_vars: dict[str, Any] | None = None


@dataclass
class PipelineConfig:
    """Top-level pipeline configuration."""

    io: IOConfig = field(default_factory=IOConfig)
    minhash: MinHashConfig = field(default_factory=MinHashConfig)
    lsh: LSHConfig = field(default_factory=LSHConfig)
    executor: ExecutorConfig = field(default_factory=ExecutorConfig)

    @property
    def num_hashes(self) -> int:
        """Total number of hash functions (num_bands * minhashes_per_band)."""
        return self.lsh.num_bands * self.lsh.minhashes_per_band

    def validate(self) -> None:
        """Validate configuration values.

        Raises:
            ValueError: If any configuration values are invalid.
        """
        if self.minhash.char_ngrams < 1:
            raise ValueError("char_ngrams must be >= 1")
        if self.minhash.char_ngrams < 20:
            import warnings

            warnings.warn(
                "char_ngrams < 20 may lead to ~5% false positives. "
                "Values >= 20 are recommended.",
                stacklevel=2,
            )
        if self.lsh.num_bands < 1:
            raise ValueError("num_bands must be >= 1")
        if self.lsh.minhashes_per_band < 1:
            raise ValueError("minhashes_per_band must be >= 1")
        if not (1 <= self.lsh.bands_per_iteration <= self.lsh.num_bands):
            raise ValueError(
                f"bands_per_iteration must be in [1, {self.lsh.num_bands}], "
                f"got {self.lsh.bands_per_iteration}"
            )


def load_config(config_path: str | Path) -> PipelineConfig:
    """Load pipeline configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        PipelineConfig with values from the file.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If the configuration is invalid.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    io_cfg = IOConfig(**raw.get("io", {}))
    minhash_cfg = MinHashConfig(**raw.get("minhash", {}))
    lsh_cfg = LSHConfig(**raw.get("lsh", {}))
    executor_cfg = ExecutorConfig(**raw.get("executor", {}))

    config = PipelineConfig(
        io=io_cfg,
        minhash=minhash_cfg,
        lsh=lsh_cfg,
        executor=executor_cfg,
    )
    config.validate()
    return config
