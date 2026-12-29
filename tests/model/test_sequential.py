"""
Tests of the `Sequential` component.
"""

import numpy as np
import torch
import torch.nn as nn

from mytorch.activation.sigmoid import Sigmoid
from mytorch.model.sequential import Sequential

def test_sequential_matches_pytorch(
    inputs_3x10,
    affine_5x10,
    affine_3x5,
    affine_1x3,
    linear_5x10,
    linear_3x5,
    linear_1x3,
):
    """
    Test that the `Sequential` forward pass output matches the expected output from
    a PyTorch reference implementation (`nn.Sequential`).
    """
    sequential = Sequential([
        affine_5x10,
        Sigmoid(),
        affine_3x5,
        Sigmoid(),
        affine_1x3,
        Sigmoid(),
    ])

    reference = nn.Sequential(
        linear_5x10,
        nn.Sigmoid(),
        linear_3x5,
        nn.Sigmoid(),
        linear_1x3,
        nn.Sigmoid(),
    )

    actual = sequential.forward(inputs_3x10)
    expected = reference(torch.tensor(inputs_3x10)).detach().numpy()

    np.testing.assert_allclose(actual, expected)
