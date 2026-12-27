"""
Tests of the `Dense` layer class.
"""

import numpy as np
import torch
import torch.nn as nn

import mytorch.layer.dense as my


def test_my_dense_matches_pytorch_no_activation():
    """
    Test that the `Dense` forward pass output matches the expected output from
    a PyTorch reference implementation when no activation function is given.
    """
    out_features = 3
    in_features = 2

    weights = np.array([
        [0.4, 0.7],
        [0.2, 0.3],
        [0.7, 0.2],
    ])
    bias = np.array([[0.1, 0.8, 0.2]])

    dense = my.Dense(out_features, in_features)
    dense.weights = weights
    dense.bias = bias

    reference = nn.Linear(in_features, out_features)
    reference.weight.data = torch.tensor(weights)
    reference.bias.data = torch.tensor(bias)

    inputs = np.array([
        [0.1, 0.1],
        [0.4, 0.3],
        [0.7, 0.5],
    ])

    actual = dense.forward(inputs)
    expected = reference(torch.tensor(inputs)).detach().numpy()

    np.testing.assert_allclose(actual, expected)
