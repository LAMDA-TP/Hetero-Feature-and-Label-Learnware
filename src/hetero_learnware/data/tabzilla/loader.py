"""Read the selected preprocessed TabZilla dataset without a metadata cache.

Derived from naszilla/tabzilla (Apache-2.0; see licenses/).
"""
import gzip
import json
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.preprocessing import MinMaxScaler


class TabularDataset(object):
    def __init__(
        self,
        name: str,
        X: np.ndarray,
        y: np.ndarray,
        cat_idx: list,
        target_type: str,
        num_classes: int,
        num_features: Optional[int] = None,
        num_instances: Optional[int] = None,
        cat_dims: Optional[list] = None,
        split_indeces: Optional[list] = None,
        split_source: Optional[str] = None,
        column_names: Optional[list] = None,
    ) -> None:
        """
        name: name of the dataset
        X: matrix of shape (num_instances x num_features)
        y: array of length (num_instances)
        cat_idx: indices of categorical features
        target_type: {"regression", "classification", "binary"}
        num_classes: 1 for regression and binary tasks, or the class count for multiclass tasks
        num_features: number of features
        num_instances: number of instances
        split_indeces: specifies dataset splits as a list of dictionaries, with entries "train", "val", and "test".
            Each entry contains the indices for the training, validation, and test sets.

        ref: https://github.com/naszilla/tabzilla/blob/main/TabZilla/tabzilla_datasets.py
        """
        assert isinstance(X, np.ndarray), "X must be an instance of np.ndarray"
        assert isinstance(y, np.ndarray), "y must be an instance of np.ndarray"
        assert (
            X.shape[0] == y.shape[0]
        ), "X and y must match along their 0-th dimensions"
        assert len(X.shape) == 2, "X must be 2-dimensional"
        assert len(y.shape) == 1, "y must be 1-dimensional"

        if num_instances is not None:
            assert (
                X.shape[0] == num_instances
            ), f"first dimension of X must be equal to num_instances. X has shape {X.shape}"
            assert y.shape == (
                num_instances,
            ), f"shape of y must be (num_instances, ). y has shape {y.shape} and num_instances={num_instances}"
        else:
            num_instances = X.shape[0]

        if num_features is not None:
            assert (
                X.shape[1] == num_features
            ), f"second dimension of X must be equal to num_features. X has shape {X.shape}"
        else:
            num_features = X.shape[1]

        if len(cat_idx) > 0:
            assert (
                max(cat_idx) <= num_features - 1
            ), f"max index in cat_idx is {max(cat_idx)}, but num_features is {num_features}"
        assert target_type in ["regression", "classification", "binary"]

        if target_type == "regression":
            assert num_classes == 1
        elif target_type == "binary":
            assert num_classes == 1
        elif target_type == "classification":
            assert num_classes > 2

        self.name = name
        self.X = X
        self.y = y
        self.cat_idx = cat_idx
        self.target_type = target_type
        self.num_classes = num_classes
        self.num_features = num_features
        self.cat_dims = cat_dims
        self.num_instances = num_instances
        self.split_indeces = split_indeces
        self.split_source = split_source
        self.column_names = column_names

    @classmethod
    def read(cls, p: Path):
        """read a dataset from a folder"""

        X_path = p.joinpath("X.npy.gz")
        y_path = p.joinpath("y.npy.gz")
        metadata_path = p.joinpath("metadata.json")
        split_indeces_path = p / "split_indeces.npy.gz"

        assert X_path.exists(), f"path to X does not exist: {X_path}"
        assert y_path.exists(), f"path to y does not exist: {y_path}"
        assert (
            metadata_path.exists()
        ), f"path to metadata does not exist: {metadata_path}"
        assert (
            split_indeces_path.exists()
        ), f"path to split indeces does not exist: {split_indeces_path}"

        with gzip.GzipFile(X_path, "r") as f:
            X = np.load(f, allow_pickle=True)
        with gzip.GzipFile(y_path, "r") as f:
            y = np.load(f)
        with gzip.GzipFile(split_indeces_path, "rb") as f:
            split_indeces = np.load(f, allow_pickle=True)

        with open(metadata_path, "r") as f:
            kwargs = json.load(f)

        kwargs["X"], kwargs["y"], kwargs["split_indeces"] = X, y, split_indeces
        return cls(**kwargs)


class TabzillaLoader:
    def __init__(self, data_root):
        self.datasets_path = Path(data_root)
        if not self.datasets_path.is_dir():
            raise FileNotFoundError(
                f"TabZilla datasets not found: {data_root}. Set data.root in the config."
            )

    def get_split_dataset(self, dataset_name):
        """Use the first stored split, combining validation and test indices."""
        dataset = TabularDataset.read(self.datasets_path / dataset_name)
        X, y = dataset.X.astype(np.float32), dataset.y.astype(np.float32)
        task_type = (
            "regression" if dataset.target_type == "regression" else "classification"
        )
        column_names = dataset.column_names
        if not (
            isinstance(column_names, list)
            and len(column_names) == dataset.num_features
            and all(isinstance(name, str) for name in column_names)
        ):
            column_names = [f"feature_{i}" for i in range(dataset.num_features)]
        split = dataset.split_indeces[0]
        train_indices = split["train"]
        test_indices = np.concatenate([split["val"], split["test"]], axis=0)
        X_train, X_test = X[train_indices], X[test_indices]
        y_train, y_test = y[train_indices], y[test_indices]
        if task_type == "regression":
            scaler = MinMaxScaler()
            scaler.fit(y_train.reshape(-1, 1))
            y_train = scaler.transform(y_train.reshape(-1, 1)).reshape(-1)
            y_test = scaler.transform(y_test.reshape(-1, 1)).reshape(-1)
        return {
            "task_name": dataset_name,
            "task_type": task_type,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "column_names": column_names,
            "num_classes": dataset.num_classes,
        }
