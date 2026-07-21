
import abc


class LipschitzLayer(abc.ABC):

    k_coef_lip = 1.0
    """variable used to store the lipschitz factor"""
    coef_lip = None
    """
    define correction coefficient (ie. Lipschitz bound ) of the layer
    ( multiply the output of the layer by this constant )
    """

    def set_klip_factor(self, klip_factor):
        pass

    @abc.abstractmethod
    def _compute_lip_coef(self, input_shape=None):
        """
        Some layers (like convolution) cannot ensure a strict Lipschitz constant (as
        the Lipschitz factor depends on the input data). Those layers then rely on the
        computation of a bounding factor. This function allows to compute this factor.
        Args:
            input_shape: the shape of the input of the layer.
        Returns:
            the bounding factor.
        """
        pass

    def _init_lip_coef(self, input_shape):
        """
        Initialize the Lipschitz coefficient of a layer.
        Args:
            input_shape: the layers input shape
        Returns:
            None
        """
        self.coef_lip = self._compute_lip_coef(input_shape)

    def _get_coef(self):
        """
        Returns:
            the multiplicative coefficient to be used on the result in order to ensure
            k-Lipschitzity.
        """
        if self.coef_lip is None:
            raise RuntimeError("compute_coef must be called before calling get_coef")
        return self.coef_lip * self.k_coef_lip


class Condensable(abc.ABC):

    @abc.abstractmethod
    def condense(self):
        """
        The condense operation allows to overwrite the kernel and ensure that other
        variables are still consistent.
        Returns:
            None
        """
        pass

    @abc.abstractmethod
    def vanilla_export(self):
        """
        This operation allows to turn this Layer to its super type, easing storage and
        serving.
        Returns:
             self as super type
        """
        pass
