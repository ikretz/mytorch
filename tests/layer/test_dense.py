"""
Tests of the `Dense` layer class.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from mytorch.activation import Activation
import mytorch.layer.dense as my


@pytest.mark.parametrize(
    "activation",
    [None] + [activation for activation in Activation],
)
def test_my_dense_matches_pytorch(activation):
    """
    Test that the `Dense` forward pass output matches the expected output from
    a PyTorch reference implementation with the given optional activation function.
    """
    out_features = 3
    in_features = 2

    weights = np.array([
        [0.4, 0.7],
        [0.2, 0.3],
        [0.7, 0.2],
    ])
    bias = np.array([[0.1, 0.8, 0.2]])

    dense = my.Dense(
        out_features,
        in_features,
        activation = activation.function() if activation else None,
    )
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

    expected_activation = get_activation_pytorch(activation)
    expected = expected_activation(reference(torch.tensor(inputs))).detach().numpy()

    np.testing.assert_allclose(actual, expected)


def get_activation_pytorch(activation: Activation | None):
    """
    Map the given `activation` to its PyTorch analogue.
    """
    match activation:
        case None:
            return lambda x: x
        case Activation.SIGMOID:
            return nn.Sigmoid()
