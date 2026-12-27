"""
Provides a class for representing a single layer in a neural network.
"""

from abc import (ABCMeta, abstractmethod)

import numpy.typing as npt


class Layer(metaclass=ABCMeta):
    """
    A single layer in a neural network.
    """
    @abstractmethod
    def forward(self, a: npt.NDArray) -> npt.NDArray:
        """
        Apply the layer's forward pass.

        Args:
            a: A matrix of input activation row vectors to send through the layer.

        Returns:
            The matrix of output activation row vectors resulting from applying the
            layer's forward pass to the input.

            In general, the output has the same number of rows as the input.
        """
        pass
