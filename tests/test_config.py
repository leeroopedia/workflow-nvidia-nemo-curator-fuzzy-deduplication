"""Tests for pipeline configuration loading and validation."""

import tempfile
from pathlib import Path

import pytest
import yaml

from src.utils.config import IOConfig, LSHConfig, MinHashConfig, PipelineConfig, load_config


class TestPipelineConfig:
    def test_default_config(self):
        config = PipelineConfig()
        assert config.io.input_path == "./data/input"
        assert config.io.input_filetype == "parquet"
        assert config.minhash.char_ngrams == 24
        assert config.lsh.num_bands == 20
        assert config.lsh.minhashes_per_band == 13
        assert config.num_hashes == 260

    def test_num_hashes_property(self):
        config = PipelineConfig(
            lsh=LSHConfig(num_bands=10, minhashes_per_band=5)
        )
        assert config.num_hashes == 50

    def test_validate_passes_defaults(self):
        config = PipelineConfig()
        config.validate()  # Should not raise

    def test_validate_small_char_ngrams_warns(self):
        config = PipelineConfig(minhash=MinHashConfig(char_ngrams=10))
        with pytest.warns(UserWarning, match="false positives"):
            config.validate()

    def test_validate_invalid_char_ngrams(self):
        config = PipelineConfig(minhash=MinHashConfig(char_ngrams=0))
        with pytest.raises(ValueError, match="char_ngrams must be >= 1"):
            config.validate()

    def test_validate_invalid_num_bands(self):
        config = PipelineConfig(lsh=LSHConfig(num_bands=0))
        with pytest.raises(ValueError, match="num_bands must be >= 1"):
            config.validate()

    def test_validate_invalid_bands_per_iteration(self):
        config = PipelineConfig(
            lsh=LSHConfig(num_bands=20, bands_per_iteration=25)
        )
        with pytest.raises(ValueError, match="bands_per_iteration"):
            config.validate()


class TestLoadConfig:
    def test_load_valid_config(self, tmp_path: Path):
        config_data = {
            "io": {
                "input_path": "/data/test",
                "cache_path": "/tmp/cache",
                "output_path": "/tmp/output",
            },
            "minhash": {"char_ngrams": 30, "seed": 123},
            "lsh": {"num_bands": 15, "minhashes_per_band": 10},
        }
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(yaml.dump(config_data))

        config = load_config(config_file)
        assert config.io.input_path == "/data/test"
        assert config.minhash.char_ngrams == 30
        assert config.minhash.seed == 123
        assert config.lsh.num_bands == 15
        assert config.num_hashes == 150

    def test_load_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path.yaml")

    def test_load_empty_config(self, tmp_path: Path):
        config_file = tmp_path / "empty.yaml"
        config_file.write_text("")

        config = load_config(config_file)
        assert config.io.input_path == "./data/input"  # defaults
        assert config.lsh.num_bands == 20

    def test_load_partial_config(self, tmp_path: Path):
        config_data = {"minhash": {"seed": 99}}
        config_file = tmp_path / "partial.yaml"
        config_file.write_text(yaml.dump(config_data))

        config = load_config(config_file)
        assert config.minhash.seed == 99
        assert config.minhash.char_ngrams == 24  # default
        assert config.lsh.num_bands == 20  # default
