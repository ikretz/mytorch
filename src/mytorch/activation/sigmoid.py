"""
Provides a component that applies the sigmoid function.
"""

import numpy as np
import numpy.typing as npt

from ..component import Component


class Sigmoid(Component):
    """
    A component that applies the sigmoid function to its input.
    """
    def forward(self, a_in: npt.NDArray) -> npt.NDArray:
        """
        Apply the sigmoid function to the elements of the given array.

        Args:
            a_in: A NumPy n-dimensional array to which the sigmoid function should be applied.

        Returns:
            A NumPy n-dimensional array (guaranteed to have the same shape as the input array)
            which results from applying the sigmoid function individually to all of the elements
            of the input.
        """
        return 1.0 / (1 + np.exp(-a_in))
