"""Optimize integration weights from user requirement specifications."""
import numpy as np
from scipy.optimize import minimize


class ModelEnsembleOptimizer:
    def __init__(self, probabilities, labels, class_list, sample_weights=None):
        """
        Initialize the model ensemble optimizer.

        Parameters:
        - probabilities: list[np.ndarray]
          Each element contains model probabilities of shape (n_samples, n_classes).
        - labels: np.ndarray
          Ground-truth labels. One-dimensional labels are converted to one-hot encoding.
        - sample_weights: np.ndarray, optional
          Sample weights of shape (n_samples,). None assigns equal weights.
        """
        self.probabilities = [self._normalize(p) for p in probabilities]
        if len(labels.shape) == 1:
            aligned_labels = np.array([class_list.index(label) for label in labels])
            n_classes = self.probabilities[0].shape[1]
            one_hot = np.zeros((len(labels), n_classes))
            one_hot[np.arange(len(labels)), aligned_labels] = 1
            self.labels = one_hot
        else:
            self.labels = labels
        self.num_models = len(probabilities)

        if sample_weights is None:
            self.sample_weights = np.ones(self.labels.shape[0])
        else:
            self.sample_weights = sample_weights
        self.sample_weights = self.sample_weights / np.sum(self.sample_weights)

    @staticmethod
    def _normalize(probabilities):
        """Normalize rows, assigning no class preference to an all-zero row."""
        probabilities = np.asarray(probabilities)
        totals = np.sum(probabilities, axis=1, keepdims=True)
        empty = totals[:, 0] == 0
        divisors = totals.copy()
        divisors[empty] = 1
        normalized = probabilities / divisors
        normalized[empty] = 1 / probabilities.shape[1]
        return normalized

    def _cross_entropy_loss(self, weights):
        """Compute the cross-entropy loss of the weighted ensemble."""
        weights = np.clip(weights, 0, 1)
        weights = weights / np.sum(weights)

        p_ensemble = np.sum(
            [w * p for w, p in zip(weights, self.probabilities)], axis=0
        )

        # Clip probabilities to a small epsilon to avoid log(0).
        epsilon = 1e-12
        p_ensemble = np.clip(p_ensemble, epsilon, 1.0)

        loss = -np.sum(
            self.sample_weights[:, np.newaxis] * self.labels * np.log(p_ensemble)
        )
        return loss

    def optimize_weights(self):
        """Optimize model weights to minimize cross-entropy loss."""
        initial_weights = np.ones(self.num_models) / self.num_models

        result = minimize(
            lambda w: self._cross_entropy_loss(w),
            x0=initial_weights,
            bounds=[(0, 1)] * self.num_models,  # Weights lie in [0, 1].
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1},  # Weights sum to one.
        )

        if result.success:
            return result.x
        else:
            return np.ones(self.num_models) / self.num_models
