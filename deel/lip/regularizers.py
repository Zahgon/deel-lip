# -*- coding: utf-8 -*-
import warnings
from abc import ABC, abstractmethod

import tensorflow as tf
from tensorflow.keras.regularizers import Regularizer
from tensorflow.keras.utils import register_keras_serializable


class Lorth(ABC):
    def __init__(self, dim, kernel_shape=None, stride=1, conv_transpose=False) -> None:
        """
        Base class for Lorth regularization. Not meant to be used standalone.

        Ref. Achour & al., Existence, Stability And Scalability Of Orthogonal
        Convolutional Neural Networks (2022).
        https://www.jmlr.org/papers/v23/22-0026.html

        Args:
            dim (int): the rank of the convolution, e.g. "2" for 2D convolution.
            kernel_shape: the shape of the kernel.
            stride (int): stride used in the associated convolution
            conv_transpose (bool): whether the kernel is from a transposed convolution.
        """
        super(Lorth, self).__init__()
        self.dim = dim
        self.stride = stride
        self.conv_transpose = conv_transpose
        self.set_kernel_shape(kernel_shape)

    def _get_kernel_shape(self):
        pass

    def _compute_delta(self):
        pass

    def _alphaNormSpectral(self):
        pass

    def _check_if_orthconv_exists(self):
        pass

    def set_kernel_shape(self, shape):
        pass

    @abstractmethod
    def _compute_conv_kk(self, w):
        raise NotImplementedError()

    @abstractmethod
    def _compute_target(self, w, output_shape):
        raise NotImplementedError()

    def compute_lorth(self, w):
        pass


class Lorth2D(Lorth):
    def __init__(self, kernel_shape=None, stride=1, conv_transpose=False) -> None:
        """
        Lorth computation for 2D convolutions. Although this class allows to compute
        the regularization term, it cannot be used as it is in a layer.

        Ref. Wang & al., Orthogonal Convolutional Neural Networks (2020).
        http://arxiv.org/abs/1911.12207

        Args:
            kernel_shape: the shape of the kernel.
            stride (int): stride used in the associated convolution
            conv_transpose (bool): whether the kernel is from a transposed convolution.
        """
        dim = 2
        super(Lorth2D, self).__init__(dim, kernel_shape, stride, conv_transpose)

    def _compute_conv_kk(self, w):
        pass

    def _compute_target(self, w, convKxK_shape):
        pass


@register_keras_serializable("deel-lip", "LorthRegularizer")
class LorthRegularizer(Regularizer):
    def __init__(
        self,
        kernel_shape=None,
        stride=1,
        lambda_lorth=1.0,
        dim=2,  # 2 for 2D conv, 1 for 1D conv
        conv_transpose=False,
    ) -> None:
        """
        Regularize a conv kernel to be orthogonal (all singular values are equal to 1)
        using Lorth regularizer.

        Args:
            kernel_shape: the shape of the kernel.
            stride (int): stride used in the associated convolution
            lambda_lorth (float): weight of the orthogonalization regularization.
            dim (int): 1 for 1D convolutions, 2 for 2D convolutions. Defaults to 2.
            conv_transpose (bool): whether the kernel is from a transposed convolution.
        """
        super(LorthRegularizer, self).__init__()
        self.kernel_shape = kernel_shape
        self.stride = stride
        self.lambda_lorth = lambda_lorth
        self.dim = dim
        self.conv_transpose = conv_transpose
        if self.dim == 2:
            self.lorth = Lorth2D(kernel_shape, stride, conv_transpose)
        else:
            raise NotImplementedError("Only 2D convolutions are supported for Lorth.")

    def set_kernel_shape(self, shape):
        pass

    def __call__(self, x):
        return self.lambda_lorth * self.lorth.compute_lorth(x)

    def get_config(self):
        return {
            "kernel_shape": self.kernel_shape,
            "stride": self.stride,
            "lambda_lorth": self.lambda_lorth,
            "dim": self.dim,
            "conv_transpose": self.conv_transpose,
        }


@register_keras_serializable("deel-lip", "OrthDenseRegularizer")
class OrthDenseRegularizer(Regularizer):
    def __init__(self, lambda_orth=1.0) -> None:
        """
        Regularize a Dense kernel to be orthogonal (all singular values are equal to 1)
        minimizing W.W^T-Id

        Args:
            lambda_orth (float): regularization factor (must be positive)
        """
        super(OrthDenseRegularizer, self).__init__()
        self.lambda_orth = lambda_orth

    def _dense_orth_dist(self, w):
        pass

    def __call__(self, x):
        return self.lambda_orth * self._dense_orth_dist(x)

    def get_config(self):
        return {"lambda_orth": self.lambda_orth}
