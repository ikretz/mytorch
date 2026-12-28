"""
Tests of the `Affine` component.
"""

import numpy as np
import torch
import torch.nn as nn

from mytorch.layer.affine import Affine


def test_affine_matches_pytorch():
    """
    Test that the `Affine` forward pass output matches the expected output from
    a PyTorch reference implementation (`nn.Linear`).
    """
    out_features = 3
    in_features = 2

    weights = np.array([
        [0.4, 0.7],
        [0.2, 0.3],
        [0.7, 0.2],
    ])
    bias = np.array([[0.1, 0.8, 0.2]])

    affine = Affine(out_features, in_features)
    affine.weights = weights
    affine.bias = bias

    reference = nn.Linear(in_features, out_features)
    reference.weight.data = torch.tensor(weights)
    reference.bias.data = torch.tensor(bias)

    inputs = np.array([
        [0.1, 0.1],
        [0.4, 0.3],
        [0.7, 0.5],
    ])

    actual = affine.forward(inputs)
    expected = reference(torch.tensor(inputs)).detach().numpy()

    np.testing.assert_allclose(actual, expected)
