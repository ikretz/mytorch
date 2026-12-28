"""
Tests of the `Sigmoid` component.
"""

import numpy as np
import torch
import torch.nn as nn

from mytorch.activation.sigmoid import Sigmoid


def test_sigmoid_matches_pytorch():
    """
    Test that the `Sigmoid` forward pass matches the expected output from
    a PyTorch reference implementation (`nn.Sigmoid`).
    """
    inputs = np.array([
        [0.1, 0.1],
        [0.4, 0.3],
        [0.7, 0.5],
    ])

    actual = Sigmoid().forward(inputs)
    expected = nn.Sigmoid()(torch.tensor(inputs)).detach().numpy()

    np.testing.assert_allclose(actual, expected)
