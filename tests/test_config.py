from types import SimpleNamespace

import pytest
from transformers import Qwen3Config

from tinferx.config import Config


def fake_hf(max_len=4096):
    return SimpleNamespace(max_position_embeddings=max_len)


def make(**kwargs):
    kwargs.setdefault("hf_config", fake_hf())
    return Config("unused", **kwargs)


@pytest.mark.parametrize("requested, supported, expected", [
    (2048, 4096, 2048),
    (8192, 4096, 4096),
    (4096, 4096, 4096),
])
def test_max_model_len_is_capped(requested, supported, expected):
    config = make(max_model_len=requested, hf_config=fake_hf(supported))
    assert config.max_model_len == expected


@pytest.mark.parametrize("field, value", [
    ("kvcache_block_size", 0),
    ("kvcache_block_size", 7),
    ("kvcache_block_size", -1),
    ("tensor_parallel_size", 0),
    ("tensor_parallel_size", 9),
    ("gpu_memory_utilization", 0),
    ("gpu_memory_utilization", 1.1),
])
def test_invalid_values_are_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        make(**{field: value})


@pytest.mark.parametrize("field, value", [
    ("kvcache_block_size", 256),
    ("tensor_parallel_size", 1),
    ("tensor_parallel_size", 8),
    ("gpu_memory_utilization", 1.0),
])
def test_boundary_values_are_accepted(field, value):
    assert getattr(make(**{field: value}), field) == value


def test_missing_model_directory(tmp_path):
    with pytest.raises(ValueError, match="model directory not found"):
        Config(str(tmp_path / "nope"))


def test_loads_hf_config_from_directory(tmp_path):
    Qwen3Config(max_position_embeddings=1000).save_pretrained(tmp_path)
    config = Config(str(tmp_path))
    assert config.hf_config.model_type == "qwen3"
    assert config.max_model_len == 1000