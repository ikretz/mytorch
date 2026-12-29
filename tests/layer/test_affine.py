"""
Tests of the `Affine` component.
"""

import numpy as np
import torch


def test_affine_matches_pytorch(inputs_3x10, affine_5x10, linear_5x10):
    """
    Test that the `Affine` forward pass output matches the expected output from
    a PyTorch reference implementation (`nn.Linear`).
    """
    actual = affine_5x10.forward(inputs_3x10)
    expected = linear_5x10(torch.tensor(inputs_3x10)).detach().numpy()

    np.testing.assert_allclose(actual, expected)
