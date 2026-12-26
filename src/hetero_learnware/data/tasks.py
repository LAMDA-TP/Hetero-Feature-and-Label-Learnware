import math
import numpy as np

from sklearn.preprocessing import StandardScaler
from .utils import fill_nan
from loguru import logger
from sklearn.model_selection import StratifiedShuffleSplit
from itertools import combinations
import pandas as pd
from collections import Counter


class _FeatureTaskUtilities:
    def _get_feature_list(self):
        feature_list = {
            "X_train_list": [],
            "X_test_list": [],
        }
        for feature_block in self.feature_blocks:
            X_train = self.X_train[:, feature_block]
            X_test = self.X_test[:, feature_block]
            feature_list["X_train_list"].append(X_train)
            feature_list["X_test_list"].append(X_test)
        return feature_list

    def _get_partial_column_names(self, feature_block_list):
        feature_indices = []
        for feature_block in feature_block_list:
            feature_indices.extend(self.feature_blocks[feature_block])
        return [self.column_names[i] for i in feature_indices]

    def _get_task_column_names(self, column_names=None):
        if isinstance(column_names, list) and len(column_names) == self.n_features:
            return column_names

        logger.warning(
            f"Column names are missing or invalid for {self.task_name}; "
            "using generated feature names."
        )
        return [f"feature_{idx}" for idx in range(self.n_features)]

    def _merge_X_list(self, X_list):
        non_empty_X_list = [X for X in X_list if X.size > 0]

        if not non_empty_X_list:
            raise ValueError("All arrays are empty. Cannot merge empty arrays.")

        n_rows = non_empty_X_list[0].shape[0]
        for X in non_empty_X_list:
            if X.shape[0] != n_rows:
                raise ValueError(
                    "All non-empty arrays must have the same number of rows."
                )

        X_combined = np.concatenate(non_empty_X_list, axis=1)

        return X_combined

    def _normalize_X(self, X_train, X_test):
        if len(X_train) == 0:
            return X_train, X_test
        scaler = StandardScaler()
        scaler.fit(X_train)
        X_train = fill_nan(X_train)
        X_test = fill_nan(X_test)
        X_train = scaler.transform(X_train)
        X_test = scaler.transform(X_test)
        return X_train, X_test

    def _normalize_X_list(self, X_train_list, X_test_list):
        for i in range(len(X_train_list)):
            X_train_list[i], X_test_list[i] = self._normalize_X(
                X_train_list[i], X_test_list[i]
            )
        return X_train_list, X_test_list

    def get_learnware_feature_split_info(self):
        return self.learnware_feature_split_info

    def _get_sub_dataset(self, feature_block_list, class_list):
        """Get subset of dataset by selecting feature blocks and classes

        Parameters
        ----------
        feature_block_list : list
            List of feature block indices to select
        class_list : list
            List of class indices to select

        Returns
        -------
        dict
            Dictionary containing:
            - feature_block_assignment: List of selected feature block indices
            - class_list: List of selected class indices
            - X_train_list: List of training feature matrices
            - X_train: Merged training feature matrix
            - y_train: Training labels
            - X_test_list: List of test feature matrices
            - X_test: Merged test feature matrix
            - y_test: Test labels
            - column_names: Feature column names
        """
        feature_list = self._get_feature_list()
        X_train_list = feature_list["X_train_list"]
        X_test_list = feature_list["X_test_list"]

        if class_list is None:
            train_indices = np.arange(len(self.y_train))
            test_indices = np.arange(len(self.y_test))
            class_list = []
        else:
            train_indices = np.where(np.isin(self.y_train, class_list))
            test_indices = np.where(np.isin(self.y_test, class_list))

        X_train_list = [X_train[train_indices] for X_train in X_train_list]
        X_test_list = [X_test[test_indices] for X_test in X_test_list]
        X_train_list_filtered = []
        for i in range(len(X_train_list)):
            if i in feature_block_list:
                X_train_list_filtered.append(X_train_list[i])
            else:
                X_train_list_filtered.append(np.array([]))
        X_test_list_filtered = []
        for i in range(len(X_test_list)):
            if i in feature_block_list:
                X_test_list_filtered.append(X_test_list[i])
            else:
                X_test_list_filtered.append(np.array([]))
        y_train = self.y_train[train_indices]
        y_test = self.y_test[test_indices]

        X_train_list_filtered, X_test_list_filtered = self._normalize_X_list(
            X_train_list_filtered, X_test_list_filtered
        )

        return {
            "feature_block_assignment": feature_block_list,
            "class_list": class_list,
            "X_train_list": X_train_list_filtered,
            "X_train": self._merge_X_list(X_train_list_filtered),
            "y_train": y_train,
            "X_test_list": X_test_list_filtered,
            "X_test": self._merge_X_list(X_test_list_filtered),
            "y_test": y_test,
            "column_names": self._get_partial_column_names(feature_block_list),
        }

    def _generate_feature_blocks(self, n_blocks):
        if not 1 <= n_blocks <= self.n_features:
            raise ValueError(
                "The number of feature blocks must be between 1 and the number of features."
            )
        feature_blocks = []
        features_per_block = self.n_features // n_blocks
        remainder_features = self.n_features % n_blocks

        start = 0
        for i in range(n_blocks):
            if remainder_features > 0:
                end = start + features_per_block + 1
                remainder_features -= 1
            else:
                end = start + features_per_block
            feature_blocks.append(np.arange(start, end))
            start = end

        return feature_blocks


class TaskGenerator(_FeatureTaskUtilities):
    def __init__(
        self,
        split_data: dict,
        n_feature_splits: int = 4,
        n_learnware_blocks: int = 3,
        seed: int = 0,
    ):
        if n_learnware_blocks >= n_feature_splits:
            raise ValueError("n_learnware_blocks must be less than n_feature_splits.")

        self.task_name = split_data["task_name"]
        self.X_train = split_data["X_train"]
        self.y_train = split_data["y_train"]
        self.X_test = split_data["X_test"]
        self.y_test = split_data["y_test"]
        self.task_type = split_data["task_type"]

        self.n_classes = len(set(self.y_train))
        self.n_features = self.X_train.shape[1]
        self.column_names = self._get_task_column_names(split_data.get("column_names"))
        self.n_feature_splits = n_feature_splits
        self.n_learnware_blocks = n_learnware_blocks

        self.feature_blocks = self._generate_feature_blocks(self.n_feature_splits)
        self.feature_blocks_assignments = self._generate_feature_blocks_assignments()
        self.n_learnware_features = len(self.feature_blocks_assignments)
        self.learnware_feature_split_info = self._get_learnware_feature_split_info()
        self.rng = np.random.default_rng(seed)

    def get_learnware_task_ids(self):
        """List feature-space learnware IDs in partition order."""
        total_learnware_tasks = self.n_learnware_features
        return list(range(total_learnware_tasks))

    def get_learnware_task_by_id(self, task_id):
        feature_block_id = task_id

        feature_block_list = self.feature_blocks_assignments[feature_block_id]

        class_list = (
            list(range(self.n_classes)) if self.task_type == "classification" else None
        )

        return self._get_sub_dataset(feature_block_list, class_list)

    def _get_user_task_ids(self, n_mix):
        total_user_tasks = math.comb(self.n_feature_splits, n_mix)
        return list(range(total_user_tasks))

    def get_all_user_task_ids(self):
        """Group user task IDs by feature-block count (1 through total minus 2)."""
        all_user_task_ids = {}
        for i in range(1, self.n_feature_splits - 1):
            all_user_task_ids[i] = self._get_user_task_ids(i)
        return all_user_task_ids

    def get_user_task_by_id(self, task_id, n_mix):
        # Enumerate the chosen number of feature blocks in the original order.

        all_combinations = list(combinations(range(self.n_feature_splits), n_mix))
        feature_block_list = all_combinations[task_id]

        # Keep all classes for feature-only user tasks.
        class_list = (
            list(range(self.n_classes)) if self.task_type == "classification" else None
        )
        return self._get_sub_dataset(feature_block_list, class_list), feature_block_list

    def _generate_feature_blocks_assignments(self):
        feature_blocks_assignments = list(
            combinations(range(self.n_feature_splits), self.n_learnware_blocks)
        )
        return feature_blocks_assignments

    def sample_labeled_data(self, X_train, y_train, n_samples=10, random_state=0):
        if self.task_type == "classification":
            sss = StratifiedShuffleSplit(
                n_splits=1, train_size=n_samples, random_state=random_state
            )
            for train_index, _ in sss.split(X_train, y_train):
                selected_idx = train_index
        elif self.task_type == "regression":
            num_buckets = min(10, n_samples)
            y_binned = pd.qcut(y_train, q=num_buckets, labels=False, duplicates="drop")

            sss = StratifiedShuffleSplit(
                n_splits=1, train_size=n_samples, random_state=random_state
            )
            try:
                for train_index, _ in sss.split(X_train, y_binned):
                    selected_idx = train_index
            except ValueError as e:
                self.rng = np.random.default_rng(random_state)
                selected_idx = self.rng.choice(
                    X_train.shape[0], n_samples, replace=False
                )
                logger.warning(
                    f"Stratified sampling failed, error: {e}. Fallback to random sampling."
                )
        sample_res = {
            "X_train": X_train[selected_idx],
            "y_train": y_train[selected_idx],
        }
        return sample_res

    def _get_learnware_feature_split_info(self):
        info = {
            "dim_list": [
                len(self.feature_blocks[i]) for i in range(self.n_feature_splits)
            ],
            "feature_block_assignments": [],
        }

        for i in range(len(self.get_learnware_task_ids())):
            feature_block_assignment = self.feature_blocks_assignments[i]
            info["feature_block_assignments"].append(feature_block_assignment)
        return info


class CLSTaskGenerator(_FeatureTaskUtilities):
    def __init__(
        self,
        split_data: dict,
        n_feature_blocks_total: int = 4,
        n_feature_blocks_learnware: int = 3,
        n_class_learnware: int = 2,
        random_seed: int = 0,
    ):
        """Construct learnware feature and label assignments with a fixed random stream."""
        self.task_name = split_data["task_name"]
        self.X_train = split_data["X_train"]
        self.y_train = split_data["y_train"]
        self.X_test = split_data["X_test"]
        self.y_test = split_data["y_test"]
        self.task_type = split_data["task_type"]

        self.n_classes = len(set(self.y_train))

        self._input_check(
            n_feature_blocks_total, n_feature_blocks_learnware, n_class_learnware
        )

        self.rng = np.random.default_rng(random_seed)

        self.n_features = self.X_train.shape[1]
        self.n_feature_blocks_total = n_feature_blocks_total
        self.n_feature_blocks_learnware = n_feature_blocks_learnware
        self._initialize_feature_split()
        self.n_class_learnware = n_class_learnware
        self._initialize_class_split()
        self.learnware_feature_split_info = self._get_learnware_feature_split_info()

        self.column_names = self._get_task_column_names(split_data.get("column_names"))

    def get_learnware_task_ids(self):
        return list(
            range(self.n_feature_space_learnware * self.n_label_space_learnware)
        )

    def get_learnware_task_by_id(self, learnware_task_id):
        feature_block_id = learnware_task_id // self.n_label_space_learnware
        class_block_id = learnware_task_id % self.n_label_space_learnware

        feature_block_list = self.feature_blocks_assignments[feature_block_id]

        class_block_list = self.class_assignments_learnware[class_block_id]

        return self._get_sub_dataset(feature_block_list, class_block_list)

    def set_user_task_paras(
        self, n_feature_blocks_user, n_class_user, n_assignment_max=35
    ):
        if not 1 <= n_feature_blocks_user <= self.n_feature_blocks_total:
            raise ValueError("User feature block count exceeds the available blocks.")
        if not 2 <= n_class_user <= self.n_classes:
            raise ValueError(
                f"User class count must be between 2 and {self.n_classes}."
            )
        self.n_feature_blocks_user = n_feature_blocks_user
        self.n_class_user = n_class_user

        self.user_feature_block_assignments = list(
            combinations(range(self.n_feature_blocks_total), n_feature_blocks_user)
        )
        self.user_class_assignments = list(
            combinations(range(self.n_classes), n_class_user)
        )
        if len(self.user_class_assignments) > n_assignment_max:
            self.user_class_assignments = self.rng.choice(
                self.user_class_assignments, n_assignment_max, replace=False
            )

        self.n_feature_space_user = len(self.user_feature_block_assignments)
        self.n_label_space_user = len(self.user_class_assignments)

    def get_user_task_ids(self):
        if not hasattr(self, "n_feature_blocks_user") or not hasattr(
            self, "n_class_user"
        ):
            raise ValueError("User task parameters are not set.")
        return list(range(self.n_feature_space_user * self.n_label_space_user))

    def get_user_task_by_id(self, user_task_id):
        """Decode the task ID into a feature assignment and a class assignment."""
        feature_block_id = user_task_id // self.n_label_space_user
        class_block_id = user_task_id % self.n_label_space_user

        feature_block_list = self.user_feature_block_assignments[feature_block_id]
        class_block_list = self.user_class_assignments[class_block_id]

        return self._get_sub_dataset(feature_block_list, class_block_list)

    @staticmethod
    def sample_labeled_data(X_train, y_train, n_samples=100, random_state=0):
        rng = np.random.RandomState(random_state)

        # Start with stratified sampling.
        sss = StratifiedShuffleSplit(
            n_splits=1, train_size=n_samples, random_state=random_state
        )
        for train_index, _ in sss.split(X_train, y_train):
            selected_idx = list(train_index)

        unique_classes = np.unique(y_train)
        selected_y = y_train[selected_idx]
        class_counts = Counter(selected_y)

        for cls in unique_classes:
            if cls not in class_counts:
                cls_indices = np.where(y_train == cls)[0]
                add_idx = rng.choice(cls_indices)

                most_common_cls = max(class_counts.items(), key=lambda x: x[1])[0]
                most_common_indices = [
                    i for i, y in enumerate(selected_y) if y == most_common_cls
                ]
                remove_idx = most_common_indices[0]

                selected_idx[remove_idx] = add_idx
                selected_y = y_train[selected_idx]
                class_counts = Counter(selected_y)

        sample_res = {
            "X_train": X_train[selected_idx],
            "y_train": y_train[selected_idx],
        }

        logger.trace(
            "Sampled {} of {} rows with class counts {}",
            n_samples,
            X_train.shape[0],
            class_counts,
        )
        return sample_res

    def _initialize_feature_split(self):
        self.feature_blocks = self._generate_feature_blocks(self.n_feature_blocks_total)
        self.feature_blocks_assignments = self._generate_feature_blocks_assignments()
        self.n_feature_space_learnware = len(self.feature_blocks_assignments)

    def _initialize_class_split(self):
        self.class_assignments_learnware = self._generate_class_assignments_learnware()
        self.n_label_space_learnware = len(self.class_assignments_learnware)


    def _generate_feature_blocks_assignments(self):
        feature_blocks_assignments = list(
            combinations(
                range(self.n_feature_blocks_total), self.n_feature_blocks_learnware
            )
        )
        return feature_blocks_assignments

    def _get_learnware_feature_split_info(self):
        info = {
            "dim_list": [
                len(self.feature_blocks[i]) for i in range(self.n_feature_blocks_total)
            ],
            "feature_block_assignments": [],
        }

        for i in range(len(self.get_learnware_task_ids())):
            feature_block_assignment = self.feature_blocks_assignments[
                i // self.n_label_space_learnware
            ]
            info["feature_block_assignments"].append(feature_block_assignment)
        return info

    def _generate_class_assignments_learnware(self, n_assignment_max=35):
        class_assignments_learnware = list(
            combinations(range(self.n_classes), self.n_class_learnware)
        )
        if len(class_assignments_learnware) > n_assignment_max:
            class_assignments_learnware = self.rng.choice(
                class_assignments_learnware, n_assignment_max, replace=False
            )
        return class_assignments_learnware

    def _input_check(
        self, n_feature_blocks_total, n_feature_blocks_learnware, n_class_learnware
    ):
        if n_feature_blocks_learnware >= n_feature_blocks_total:
            raise ValueError(
                "n_feature_blocks_learnware must be less than n_feature_blocks_total."
            )
        if n_class_learnware > self.n_classes:
            raise ValueError(
                f"n_class_learnware ({n_class_learnware}) exceeds the number of classes ({self.n_classes})."
            )
