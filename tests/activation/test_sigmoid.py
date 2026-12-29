"""
Tests of the `Sigmoid` component.
"""

import numpy as np
import torch
import torch.nn as nn

from mytorch.activation.sigmoid import Sigmoid


def test_sigmoid_matches_pytorch(inputs_3x10):
    """
    Test that the `Sigmoid` forward pass matches the expected output from
    a PyTorch reference implementation (`nn.Sigmoid`).
    """
    actual = Sigmoid().forward(inputs_3x10)
    expected = nn.Sigmoid()(torch.tensor(inputs_3x10)).detach().numpy()

    np.testing.assert_allclose(actual, expected)
