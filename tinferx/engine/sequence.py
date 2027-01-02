from copy import copy
from enum import Enum, auto
from itertools import count
from ..sampling_params import SamplingParams

class SequenceStatus(Enum):
    """Enum for sequence types."""

    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:

    id_counter = count()
    block_size = 256

    def __init__(self, token_ids :list[int], sampling_params= SamplingParams()):

        self.seq_id = next(Sequence.id_counter)
        self.token_ids = copy(token_ids)
        self.status = SequenceStatus.WAITING
        self.last_token = token_ids[-1] if token_ids else None
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.is_prefill = True
        self.block_table = []
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

        if not token_ids:
            raise ValueError("token_ids must not be empty")
    def __len__(self):
        return self.num_tokens
    def __getitem__(self, key):
        return self.token_ids[key]
    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED
    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens
    @property
    def prompt_tokens(self):
        return self.token_ids[:self.num_prompt_tokens]
    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]
    @property
    def num_blocks(self): #how many blocks are needed to store the sequence
        return (self.num_tokens + self.block_size - 1) // self.block_size
    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size
    def block(self, blo):
        assert 0 <= blo < self.num_blocks, "Block index out of range"
        start = blo * self.block_size
        end = min(start + self.block_size, self.num_tokens)
        return self.token_ids[start:end]
    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        last_state = self.token_ids if self.is_prefill else self.last_token        
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table,self.is_prefill, last_state)

    def __setstate__(self, state):
        (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, self.is_prefill, last_state) = state
        if self.is_prefill:
            self.token_ids = last_state
            self.last_token = last_state[-1]
        else:
            self.token_ids = []
            self.last_token = last_state