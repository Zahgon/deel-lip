import math
import tensorflow as tf
from tensorflow.keras.losses import Loss
from tensorflow.keras.losses import Reduction
from tensorflow.keras.utils import register_keras_serializable


def _delta_multiclass(y_true, y_pred):
    pass


def _delta_binary(y_true, y_pred):
    pass


@register_keras_serializable("deel-lip", "CategoricalProvableRobustAccuracy")
class CategoricalProvableRobustAccuracy(Loss):
    def __init__(
        self,
        epsilon=36 / 255,
        lip_const=1.0,
        disjoint_neurons=True,
        reduction=Reduction.AUTO,
        name="CategoricalProvableRobustAccuracy",
    ):
        r"""

        The accuracy that can be proved at a given epsilon.

        Args:
            epsilon (float): the metric will return the guaranteed accuracy for the
                radius epsilon.
            lip_const (float): lipschitz constant of the network
            disjoint_neurons (bool): must be set to True if your model ends with a
                FrobeniusDense layer with `disjoint_neurons` set to True. Set to False
                otherwise
            reduction: the recution method when training in a multi-gpu / TPU system
            name (str): metrics name.
        """
        self.lip_const = lip_const
        self.epsilon = epsilon
        self.disjoint_neurons = disjoint_neurons
        if disjoint_neurons:
            self.certificate_factor = 2 * lip_const
        else:
            self.certificate_factor = math.sqrt(2) * lip_const
        super(CategoricalProvableRobustAccuracy, self).__init__(reduction, name)

    @tf.function
    def call(self, y_true, y_pred):
        pass

    def get_config(self):
        config = {
            "epsilon": self.epsilon,
            "lip_const": self.lip_const,
            "disjoint_neurons": self.disjoint_neurons,
        }
        base_config = super(CategoricalProvableRobustAccuracy, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


@register_keras_serializable("deel-lip", "BinaryProvableRobustAccuracy")
class BinaryProvableRobustAccuracy(Loss):
    def __init__(
        self,
        epsilon=36 / 255,
        lip_const=1.0,
        reduction=Reduction.AUTO,
        name="BinaryProvableRobustAccuracy",
    ):
        r"""

        The accuracy that can be proved at a given epsilon.

        Args:
            epsilon (float): the metric will return the guaranteed accuracy for the
                radius epsilon.
            lip_const (float): lipschitz constant of the network
            reduction: the recution method when training in a multi-gpu / TPU system
            name (str): metrics name.
        """
        self.lip_const = lip_const
        self.epsilon = epsilon
        super(BinaryProvableRobustAccuracy, self).__init__(reduction, name)

    @tf.function
    def call(self, y_true, y_pred):
        pass

    def get_config(self):
        config = {
            "epsilon": self.epsilon,
            "lip_const": self.lip_const,
        }
        base_config = super(BinaryProvableRobustAccuracy, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


@register_keras_serializable("deel-lip", "CategoricalProvableAvgRobustness")
class CategoricalProvableAvgRobustness(Loss):
    def __init__(
        self,
        lip_const=1.0,
        disjoint_neurons=True,
        negative_robustness=False,
        reduction=Reduction.AUTO,
        name="CategoricalProvableAvgRobustness",
    ):
        r"""

        Compute the average provable robustness radius on the dataset.

        $$
        \mathbb{E}_{x \in D}\left[ \frac{\phi\left(\mathcal{M}_f(x)\right)}{L_f}\right]
        $$

        $\mathcal{M}_f(x)$ is a term that: is positive when x is correctly
        classified and negative otherwise. In both case the value give the robustness
        radius around x.

        In the multiclass setup we have:

        $$
        \mathcal{M}_f(x) =f_l(x) - \max_{i \neq l} f_i(x)
        $$

        Where $D$ is the dataset, $l$ is the correct label for x and
        $L_f$ is the lipschitz constant of the network ($L = 2 \times
        \text{lip_const}$ when `disjoint_neurons=True`, $L = \sqrt{2} \times
        \text{lip_const}$ otherwise).

        When `negative_robustness` is set to `True` misclassified elements count as
        negative robustness ($\phi$ act as identity function), when set to
        `False`,
        misclassified elements yield a robustness radius of 0 ( $\phi(x)=relu(
        x)$ ). The elements are not ignored when computing the mean in both cases.

        This metric works for labels both in {1,0} and {1,-1}.

        Args:
            lip_const (float): lipschitz constant of the network
            disjoint_neurons (bool): must be set to True is your model ends with a
                FrobeniusDense layer with `disjoint_neurons` set to True. Set to False
                otherwise
            reduction: the recution method when training in a multi-gpu / TPU system
            name (str): metrics name.
        """
        self.lip_const = lip_const
        self.disjoint_neurons = disjoint_neurons
        self.negative_robustness = negative_robustness
        if disjoint_neurons:
            self.certificate_factor = 2 * lip_const
        else:
            self.certificate_factor = math.sqrt(2) * lip_const
        if self.negative_robustness:
            self.delta_correction = lambda delta: delta
        else:
            self.delta_correction = tf.nn.relu
        super(CategoricalProvableAvgRobustness, self).__init__(reduction, name)

    @tf.function
    def call(self, y_true, y_pred):
        pass

    def get_config(self):
        config = {
            "lip_const": self.lip_const,
            "disjoint_neurons": self.disjoint_neurons,
            "negative_robustness": self.negative_robustness,
        }
        base_config = super(CategoricalProvableAvgRobustness, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))


@register_keras_serializable("deel-lip", "BinaryProvableAvgRobustness")
class BinaryProvableAvgRobustness(Loss):
    def __init__(
        self,
        lip_const=1.0,
        negative_robustness=False,
        reduction=Reduction.AUTO,
        name="BinaryProvableAvgRobustness",
    ):
        r"""

        Compute the average provable robustness radius on the dataset.

        $$
        \mathbb{E}_{x \in D}\left[ \frac{\phi\left(\mathcal{M}_f(x)\right)}{L_f}\right]
        $$

        $\mathcal{M}_f(x)$ is a term that: is positive when x is correctly
        classified and negative otherwise. In both case the value give the robustness
        radius around x.

        In the binary classification setup we have:

        $$
        \mathcal{M}_f(x) = f(x) \text{ if } l=1, -f(x) \text{otherwise}
        $$

        Where $D$ is the dataset, $l$ is the correct label for x and
        $L_f$ is the lipschitz constant of the network..

        When `negative_robustness` is set to `True` misclassified elements count as
        negative robustness ($\phi$ act as identity function), when set to
        `False`,
        misclassified elements yield a robustness radius of 0 ( $\phi(x)=relu(
        x)$ ). The elements are not ignored when computing the mean in both cases.

        This metric works for labels both in {1,0} and {1,-1}.

        Args:
            lip_const (float): lipschitz constant of the network
            reduction: the recution method when training in a multi-gpu / TPU system
            name (str): metrics name.
        """
        self.lip_const = lip_const
        self.negative_robustness = negative_robustness
        if self.negative_robustness:
            self.delta_correction = lambda delta: delta
        else:
            self.delta_correction = tf.nn.relu
        super(BinaryProvableAvgRobustness, self).__init__(reduction, name)

    @tf.function
    def call(self, y_true, y_pred):
        pass

    def get_config(self):
        config = {
            "lip_const": self.lip_const,
            "negative_robustness": self.negative_robustness,
        }
        base_config = super(BinaryProvableAvgRobustness, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))
