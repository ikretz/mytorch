"""
Provides a standard interface to common activation functions.
"""

from enum import Enum, auto
from typing import Callable

import numpy.typing as npt

from . import sigmoid


class Activation(Enum):
    """
    A collection of common activation functions.
    """
    SIGMOID = auto()

    def function(self) -> Callable[[npt.NDArray], npt.NDArray]:
        """
        Return the underlying activation function for use in a layer.
        """
        match self:
            case Activation.SIGMOID:
                return sigmoid.sigmoid
