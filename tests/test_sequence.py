import pytest
from tinferx.engine.sequence import Sequence
from tinferx.sampling_params import SamplingParams


@pytest.mark.parametrize("n, blocks, last", [(1, 1, 1), (256, 1, 256), (257, 2, 1), (512, 2, 256)])
def test_block_math(n, blocks, last):
    seq = Sequence(list(range(n)), SamplingParams())
    assert seq.num_blocks == blocks
    assert seq.last_block_num_tokens == last

def test_last_token():
    seq = Sequence([1, 2, 3], SamplingParams())
    assert seq.last_token == 3
    seq.append_token(9)
    assert seq.last_token == 9