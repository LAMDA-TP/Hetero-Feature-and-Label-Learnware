"""Feature-and-label tasks with classwise learnware preparation."""
from pathlib import Path
import hashlib

import numpy as np
from loguru import logger

from .artifacts import LearnwareStore
from .noise import normalize_noise, noise_enabled, perturb_labels
from .tabzilla import TabzillaLoader
from .tasks import CLSTaskGenerator
from .utils import evaluate_loss
from hetero_learnware.models import train_lgb_model
from hetero_learnware.randomness import fix_seed
from hetero_learnware.specifications import LabeledSpecificationCLS


class LearnwareBenchmarkCLS:
    def __init__(
        self,
        dataset_name,
        n_feature_blocks_total=4,
        n_feature_blocks_learnware=3,
        n_class_learnware=2,
        random_seed=0,
        learnware_label_noise_config=None,
        bad_learnware_ratio=1.0,
        *,
        data_root,
        artifact_dir,
    ):
        self.dataset_name = dataset_name
        self.random_seed = random_seed
        self.learnware_label_noise_config = normalize_noise(
            learnware_label_noise_config,
            classification_only=True,
        )
        self.bad_learnware_ratio = float(bad_learnware_ratio)
        if not 0 <= self.bad_learnware_ratio <= 1:
            raise ValueError("bad_learnware_ratio must be in [0, 1].")
        split_dataset = TabzillaLoader(data_root).get_split_dataset(dataset_name)
        self.task_type = split_dataset["task_type"]
        if self.task_type != "classification":
            raise ValueError("Feature-and-label heterogeneity requires classification.")
        class_tag = "MAX" if n_class_learnware is None else str(n_class_learnware)
        # Keep this tag stable so the same seed selects the same learnwares for label noise.
        self.model_hub_dir = f"feature_total{n_feature_blocks_total}_learnware{n_feature_blocks_learnware}_classes{class_tag}"
        if n_class_learnware is None:
            n_class_learnware = split_dataset["num_classes"]
        self.task_generator = CLSTaskGenerator(
            split_data=split_dataset,
            n_feature_blocks_total=n_feature_blocks_total,
            n_feature_blocks_learnware=n_feature_blocks_learnware,
            n_class_learnware=n_class_learnware,
            random_seed=random_seed,
        )
        self.learnware_task_ids = self.task_generator.get_learnware_task_ids()
        self.bad_learnware_ids = self._select_bad_learnware_ids()
        self.stores = {
            variant: LearnwareStore(
                Path(artifact_dir) / dataset_name / variant,
                self.task_type,
                ["LabeledSpecificationCLS"],
            )
            for variant in ["clean", "noisy"]
        }

    def _select_bad_learnware_ids(self):
        if (
            not noise_enabled(self.learnware_label_noise_config)
            or self.bad_learnware_ratio <= 0
        ):
            return []

        learnware_task_ids = list(self.learnware_task_ids)
        n_learnwares = len(learnware_task_ids)
        if self.bad_learnware_ratio >= 1:
            return sorted(learnware_task_ids)

        n_bad = int(round(n_learnwares * self.bad_learnware_ratio))
        n_bad = max(1, min(n_learnwares, n_bad))
        seed_material = (
            f"{self.learnware_label_noise_config['seed']}|{self.dataset_name}|"
            f"{self.model_hub_dir}"
        )
        seed = int(hashlib.md5(seed_material.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        permuted_ids = rng.permutation(learnware_task_ids)
        return sorted(int(idx) for idx in permuted_ids[:n_bad])

    def get_learnware_label_noise_setup(self):
        return {
            "learnware_label_noise": self.learnware_label_noise_config,
            "bad_learnware_ratio": self.bad_learnware_ratio
            if noise_enabled(self.learnware_label_noise_config)
            else 0.0,
            "bad_learnware_ids": self.bad_learnware_ids,
            "model_hub_dir": self.model_hub_dir,
        }

    def _store(self, task_id):
        return self.stores["noisy" if task_id in self.bad_learnware_ids else "clean"]

    def prepare(self, reduced_set_size, cuda_idx):
        for task_id in self.learnware_task_ids:
            store = self._store(task_id)
            if store.model_path(task_id).is_file():
                continue
            task = self.task_generator.get_learnware_task_by_id(task_id)
            y = task["y_train"]
            if task_id in self.bad_learnware_ids:
                y = perturb_labels(
                    y, task_id, self.learnware_label_noise_config, self.task_type
                )
            model = train_lgb_model(task["X_train"], y, self.task_type)
            store.save_model(task_id, model)
            logger.info("Prepared model for {}/{}", self.dataset_name, task_id)
        for task_id in self.learnware_task_ids:
            store = self._store(task_id)
            if store.has_specifications(task_id):
                continue
            X = self.task_generator.get_learnware_task_by_id(task_id)["X_train"]
            y_prediction = store.load_model(task_id, cuda_idx).predict(X)
            fix_seed(self.random_seed)
            spec = LabeledSpecificationCLS(cuda_idx=cuda_idx)
            spec.generate_stat_spec_from_data(X=X, y=y_prediction, K=reduced_set_size)
            store.save_specification(task_id, spec)

    def get_learnware_task_ids(self):
        return self.learnware_task_ids

    def get_learnware_by_id(self, task_id, cuda_idx):
        if task_id not in self.learnware_task_ids:
            raise ValueError(f"Unknown learnware task: {task_id}")
        return self._store(task_id).load(task_id, cuda_idx)

    def set_user_task_paras(self, n_feature_blocks_user, n_class_user):
        self.task_generator.set_user_task_paras(n_feature_blocks_user, n_class_user)

    def get_user_task_ids(self):
        return self.task_generator.get_user_task_ids()

    def get_user_task_by_id(self, task_id):
        return self.task_generator.get_user_task_by_id(task_id)

    def sample_labeled_data(self, X_train, y_train, n_samples, random_state):
        return self.task_generator.sample_labeled_data(
            X_train, y_train, n_samples, random_state
        )

    def get_learnware_feature_split_info(self):
        return self.task_generator.get_learnware_feature_split_info()

    def evaluate(self, y_true, y_pred, class_list):
        return evaluate_loss(self.task_type, y_true, y_pred, class_list)
