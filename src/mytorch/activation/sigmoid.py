"""
Provides the standard sigmoid activation function.
"""

import numpy as np
import numpy.typing as npt


def sigmoid(zs: npt.NDArray) -> npt.NDArray:
    """
    Apply the sigmoid function to the elements of the given array.

    Args:
        zs: A NumPy n-dimensional array to which the sigmoid function should be applied.

    Returns:
        A NumPy n-dimensional array (guaranteed to have the same shape as the input array)
        which results from applying the sigmoid function individually to all of the elements
        of the input.
    """
    return 1.0 / (1 + np.exp(-zs))
