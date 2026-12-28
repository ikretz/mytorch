"""
Provides a class representing fully-connected affine layers in a neural network.
"""

from typing import Callable

import numpy as np
import numpy.typing as npt

from ..component import Component


class Affine(Component):
    """
    A fully-connected neural network layer that applies an affine transformation.
    """
    def __init__(
        self,
        out_features: int,
        in_features: int,
    ):
        """
        Initialize a new `Affine` instance.

        Args:
            out_features: The dimension of vectors in the codomain of the layer's forward pass.
            in_features: The dimension of vectors in the domain of the layer's forward pass.

        Raises:
            ValueError:
                `out_features` or `in_features` is unsuitable for describing the dimensions of a matrix.
        """
        if out_features < 1 or in_features < 1:
            raise ValueError(f"Unsuitable out_features = {out_features} or in_features = {in_features}")

        # TODO(ikretz): Add Glorot weights initialization
        self._weights = np.zeros((out_features, in_features))
        self._bias = np.zeros((1, out_features))

    @property
    def weights(self) -> npt.NDArray:
        """
        Return a read-only view into the layer's weights.

        Returns:
            A read-only view into the NumPy two-dimensional array `self._weights` containing
            the layer's weights. Each row of the matrix contains a single unit's weights.
        """
        weights_view = self._weights.view()
        weights_view.flags.writable = False

        return weights_view

    @weights.setter
    def weights(self, weights: npt.NDArray):
        """
        Set the layer's weights directly.

        Args:
            weights:
                A NumPy two-dimensional array containing the weights to be set for the layer.
                This method updates `self._weights` with a separate copy of `weights` that it owns.

        Raises:
            ValueError: `weights` does not have the same shape as `self._weights`.
            TypeError: The entries in `weights` are not of a NumPy floating point type.
        """
        if weights.shape != self._weights.shape:
            raise ValueError(f"Given weights matrix has incompatible shape (want {self._weights.shape})")
        if not np.issubdtype(weights.dtype, np.floating):
            raise TypeError("Require weights matrix with entries of a floating point type")

        self._weights = weights.copy()

    @property
    def bias(self) -> npt.NDArray:
        """
        Return a read-only view into the layer's bias vector.

        Returns:
            A read-only view into the NumPy two-dimensional row vector `self._bias` containing
            the layer's vector of biases, one per unit.
        """
        bias_view = self._bias.view()
        bias_view.flags.writable = False

        return bias_view

    @bias.setter
    def bias(self, bias: npt.NDArray):
        """
        Set the layer's bias vector directly.

        Args:
            bias: A NumPy two-dimensional array containing the row vector of biases to be set
            for the layer. This method updates `self._bias` with a separate copy of `bias` that
            it owns.

        Raises:
            ValueError: `bias` does not have the same shape as `self._bias`.
            TypeError: The entries in `bias` are not of a NumPy floating point type.
        """
        if bias.shape != self._bias.shape:
            raise ValueError(f"Given bias vector has incompatible shape (want {self._bias.shape})")
        if not np.issubdtype(bias.dtype, np.floating):
            raise TypeError("Require bias vector with entries of a floating point type")

        self._bias = bias.copy()

    def forward(self, a_in: npt.NDArray) -> npt.NDArray:
        """
        Apply the layer's forward pass.

        Args:
            a_in: A matrix of input activation row vectors to send through the layer.

        Returns:
            The matrix of output activation row vectors resulting from applying the
            layer's forward pass to the input.

            The output is guaranteed to have the same number of rows as the input.
        """
        return a_in @ self._weights.T + self._bias
