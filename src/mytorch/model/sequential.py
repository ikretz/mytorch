"""
Provides a class representing a model built from a sequence of other components.
"""

import numpy.typing as npt

from ..component import Component


class Sequential(Component):
    """
    A model built from a sequence of other components.
    """
    def __init__(self, components: list[Component]):
        """
        Initialize a new `Sequential` instance.

        Args:
            components: The component sequence that defines the desired `Sequential` instance.
        """
        self._components = components

    def forward(self, a_in: npt.NDArray) -> npt.NDArray:
        """
        Apply the model's forward pass by sequentially applying each constituent component's
        own forward pass.

        Args:
            a_in: A matrix of input activation row vectors to send through the model.

        Returns:
            The matrix of output activation row vectors resulting from applying the
            model's forward pass to the input.

            The output is guaranteed to have the same number of rows as the input.
        """
        a_out = a_in

        for component in self._components:
            a_out = component.forward(a_out)

        return a_out
