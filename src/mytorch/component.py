"""
Provides a class for representing components of neural networks.
"""

from abc import (ABCMeta, abstractmethod)

import numpy.typing as npt


class Component(metaclass=ABCMeta):
    """
    A self-contained component of a neural network mapping inputs to outputs.
    """
    @abstractmethod
    def forward(self, a: npt.NDArray) -> npt.NDArray:
        """
        Apply the component's forward pass.

        Args:
            a: A matrix of input activation row vectors to be mapped by the component.

        Returns:
            The matrix of output activation row vectors resulting from applying the
            component's forward pass to the input.
        """
        pass
