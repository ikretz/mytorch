"""
Text fixtures and utilities.
"""

import numpy as np
import numpy.typing as npt
import pytest
import torch
import torch.nn as nn

from mytorch.layer.affine import Affine


@pytest.fixture
def inputs_3x10() -> npt.NDArray:
    return np.array([
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        [0.1, 0.3, 0.5, 0.7, 0.9, 0.7, 0.5, 0.3, 0.1, 0.3],
        [0.0, 0.2, 0.4, 0.6, 0.8, 0.6, 0.4, 0.2, 0.0, 0.2],
    ])


@pytest.fixture
def parameters_5x10() -> tuple[npt.NDArray, npt.NDArray]:
    return (
        np.array([
            [0.4, 0.7, 0.6, 0.4, 0.6, 0.2, 0.1, 0.1, 0.9, 0.9],
            [0.2, 0.3, 0.3, 0.4, 0.7, 0.8, 0.8, 0.1, 0.4, 0.4],
            [0.7, 0.2, 0.7, 0.3, 0.4, 0.5, 0.5, 0.8, 0.1, 0.2],
            [0.1, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.4, 0.5, 0.7],
            [0.5, 0.9, 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1, 0.8],
        ]),
        np.array([[0.1, 0.8, 0.2, 0.3, 0.9]]),
    )


@pytest.fixture
def parameters_3x5() -> tuple[npt.NDArray, npt.NDArray]:
    return (
        np.array([
            [0.1, 0.1, 0.2, 0.1, 0.9],
            [0.2, 0.9, 0.7, 0.5, 0.4],
            [0.3, 0.4, 0.5, 0.6, 0.1],
        ]),
        np.array([[0.1, 0.2, 0.3]]),
    )


@pytest.fixture
def parameters_1x3() -> tuple[npt.NDArray, npt.NDArray]:
    return (
        np.array([[0.7, 0.6, 0.5]]),
        np.array([[0.3]]),
    )


@pytest.fixture
def affine_5x10(parameters_5x10: tuple[npt.NDArray, npt.NDArray]) -> Affine:
    return get_affine(parameters_5x10[0], parameters_5x10[1])


@pytest.fixture
def linear_5x10(parameters_5x10: tuple[npt.NDArray, npt.NDArray]) -> nn.Linear:
    return get_pytorch_linear(parameters_5x10[0], parameters_5x10[1])


@pytest.fixture
def affine_3x5(parameters_3x5: tuple[npt.NDArray, npt.NDArray]) -> Affine:
    return get_affine(parameters_3x5[0], parameters_3x5[1])


@pytest.fixture
def linear_3x5(parameters_3x5: tuple[npt.NDArray, npt.NDArray]) -> nn.Linear:
    return get_pytorch_linear(parameters_3x5[0], parameters_3x5[1])


@pytest.fixture
def affine_1x3(parameters_1x3: tuple[npt.NDArray, npt.NDArray]) -> Affine:
    return get_affine(parameters_1x3[0], parameters_1x3[1])


@pytest.fixture
def linear_1x3(parameters_1x3: tuple[npt.NDArray, npt.NDArray]) -> nn.Linear:
    return get_pytorch_linear(parameters_1x3[0], parameters_1x3[1])


def get_affine(weights: npt.NDArray, bias: npt.NDArray) -> Affine:
    """
    Return an `Affine` component with the given `weights` and `bias`.

    Args:
        weights: The weights matrix for the desired layer.
        bias: The bias vector for the desired layer.

    Returns:
        An `Affine` instance initialized with the given `weights` matrix
        and `bias` vector.

    Raises:
        AssertionError: `weights` or `bias` are of an incompatible shape.
    """
    out_features, in_features = check_parameters(weights, bias)

    affine = Affine(out_features, in_features)
    affine.weights = weights
    affine.bias = bias

    return affine


def get_pytorch_linear(weights: npt.NDArray, bias: npt.NDArray) -> nn.Linear:
    """
    Return a PyTorch `nn.Linear` instance with the given `weights` and `bias`.

    Args:
        weights: The weights matrix for the desired layer.
        bias: The bias vector for the desired layer.

    Returns:
        An `nn.Linear` instance initialized with the given `weights` matrix
        and `bias` vector.

    Raises:
        AssertionError: `weights` or `bias` are of an incompatible shape.
    """
    out_features, in_features = check_parameters(weights, bias)

    linear = nn.Linear(in_features, out_features)
    linear.weight.data = torch.tensor(weights)
    linear.bias.data = torch.tensor(bias)

    return linear


def check_parameters(weights: npt.NDArray, bias: npt.NDArray) -> tuple[int, int]:
    """
    Perform a sanity check on the given `weights` matrix and `bias` vector.

    Args:
        weights: An m x n matrix of weights.
        bias: A 1 x n row vector of biases.

    Returns:
        A `tuple[int, int]` representing `(out_features, in_features)` for the
        given set of parameters.

    Raises:
        AssertionError:
            `weights` is not a matrix or `bias` is not a row vector compatible with `weights`.
    """
    assert len(weights.shape) == 2
    out_features, in_features = weights.shape
    
    assert bias.shape == (1, out_features)

    return out_features, in_features
