"""Feature-block operations, numeric conversion and task metrics."""
import math
from typing import Union

import numpy as np
import torch
from sklearn.metrics import accuracy_score, mean_squared_error


def fill_nan(data):
    """Keep the original column-mean imputation and reject entirely missing columns."""
    for col in range(data.shape[1]):
        if np.isnan(data[:, col]).all():
            raise ValueError(f"Column {col} is entirely NaN.")
    filled = np.copy(data)
    for col in range(data.shape[1]):
        value = np.nanmean(data[:, col])
        mask = np.isnan(data[:, col])
        filled[mask, col] = value
    return filled


def convert_to_numpy(array: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """
    Converts input array to a numpy array.

    Parameters:
    array (Union[np.ndarray, torch.Tensor]): Input array which can be either a numpy array or a PyTorch tensor.

    Returns:
    np.ndarray: Converted numpy array.

    Raises:
    TypeError: If the input array type is not supported.
    """
    if isinstance(array, np.ndarray):
        return array
    try:
        return array.detach().cpu().numpy()
    except AttributeError:
        raise TypeError(
            f"Unsupported type for array. Expected numpy.ndarray or torch.Tensor, currently got {type(array)}."
        )


def evaluate_loss(
    task_type: str,
    y_true: Union[np.ndarray, torch.Tensor],
    y_predict: Union[np.ndarray, torch.Tensor],
    model_classes: list = None,
) -> float:
    """
    Evaluates predictions that are labels or probabilities using the task metric.
    Supports numpy arrays and tensors as input formats.

    Parameters:
    task_type (str): Type of task, "classification" or "regression".
    y_true (Union[np.ndarray, torch.Tensor]): True labels or values.
    y_predict (Union[np.ndarray, torch.Tensor]): Predicted probabilities (for classification) or predicted values (for regression).

    Returns:
    float: Accuracy for classification or RMSE for regression.

    Raises:
    ValueError: If the task type is unsupported or the prediction shape is unexpected in classification.
    """
    y_true = convert_to_numpy(y_true)
    y_predict = convert_to_numpy(y_predict)

    if task_type == "classification":
        if y_predict.ndim == 2 and y_predict.shape[1] > 1:
            y_pred_labels = np.argmax(y_predict, axis=1)
            y_pred_labels = [int(i) for i in y_pred_labels]
            if model_classes is not None:
                y_pred_labels = [model_classes[i] for i in y_pred_labels]
            y_pred_labels = np.array(y_pred_labels)
        elif y_predict.ndim == 1 or (y_predict.ndim == 2 and y_predict.shape[1] == 1):
            y_pred_labels = np.squeeze(y_predict)
        else:
            raise ValueError("Unexpected shape for y_predict in classification.")

        accuracy = accuracy_score(y_true, y_pred_labels)

        return accuracy
    elif task_type == "regression":
        rmse = math.sqrt(mean_squared_error(y_true, y_predict))
        return rmse
    else:
        raise ValueError(
            "Unsupported task type. `task_type` must be 'classification' or 'regression'."
        )


def split_feature(X, dim_list, feature_blocks_assignment):
    dim_list_select = [dim_list[i] for i in feature_blocks_assignment]
    total_feature_blocks = len(dim_list)

    num_features = X.shape[1]
    dim_sum_select = sum(dim_list_select)

    if dim_sum_select != num_features:
        raise ValueError(
            f"The sum of dimensions in dim_list must equal the number of features in X, currently sum of dim_list: {dim_sum_select}, number of features in X: {num_features}"
        )

    X_list = []
    start_index = 0
    for dim in dim_list_select:
        end_index = start_index + dim
        X_list.append(X[:, start_index:end_index])
        start_index = end_index

    X_list_filtered = []
    for i in range(total_feature_blocks):
        if i in feature_blocks_assignment:
            X_list_filtered.append(X_list[feature_blocks_assignment.index(i)])
        else:
            # Missing feature blocks are represented by empty arrays.
            X_list_filtered.append(np.array([]))

    return X_list_filtered
