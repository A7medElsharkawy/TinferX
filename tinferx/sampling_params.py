"""
SamplingParams: temperature, max_tokens, ignore_eos.
"""
from dataclasses import dataclass

@dataclass(slots=True)
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 256
    ignore_eos: bool = False
    top_p: float = 1.0
    top_k: int = 0
    seed: int = 0

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError("Temperature must be non-negative.")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")
        if not (0 <= self.top_p <= 1):
            raise ValueError("top_p must be in the range [0, 1].")
        if self.top_k < 0:
            raise ValueError("top_k must be non-negative.")


