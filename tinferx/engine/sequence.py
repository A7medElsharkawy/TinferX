from copy import copy
from enum import Enum, auto
from itertools import count


class SequenceType(Enum):
    """Enum for sequence types."""

    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()