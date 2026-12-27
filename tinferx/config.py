import os
from transformers import AutoConfig, PretrainedConfig
from dataclasses import dataclass

@dataclass
class Config:
    model_path: str
    max_num_seqs: int = 512
    max_num_batched_tokens: int = 16384
    max_model_len: int = 2048
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    eos: int = -1
    hf_config: PretrainedConfig | None = None

    def __post_init__(self):
        if self.kvcache_block_size <= 0  or self.kvcache_block_size % 256 != 0:
            raise ValueError("kvcache_block_size must be a multiple of 256")
        if not 1 <= self.tensor_parallel_size <= 8:
            raise ValueError("tensor_parallel_size must be between 1 and 8")
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if self.hf_config is None:
            if not os.path.isdir(self.model_path):
                raise ValueError(f"model directory not found: {self.model_path}")
            self.hf_config = AutoConfig.from_pretrained(self.model_path)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)