"""Feature-heterogeneous tasks and preparation of their learnwares."""
from pathlib import Path

from loguru import logger

from .artifacts import LearnwareStore
from .noise import normalize_noise, noise_enabled, perturb_labels
from .tabzilla import TabzillaLoader
from .tasks import TaskGenerator
from .utils import evaluate_loss
from hetero_learnware.models import train_lgb_model, train_torch_mlp_model
from hetero_learnware.randomness import fix_seed
from hetero_learnware.specifications import (
    LabeledSpecification,
    LabeledSpecificationCLS,
)


class LearnwareBenchmark:
    def __init__(
        self,
        dataset_name,
        n_splits=4,
        n_learnware_blocks=3,
        seed=0,
        learnware_label_noise_config=None,
        learnware_model_type="lgb",
        *,
        data_root,
        artifact_dir,
    ):
        self.dataset_name = dataset_name
        self.learnware_model_type = learnware_model_type
        if learnware_model_type not in {"lgb", "mlp"}:
            raise ValueError("learnware_model_type must be lgb or mlp")
        self.learnware_label_noise_config = normalize_noise(
            learnware_label_noise_config
        )
        split_dataset = TabzillaLoader(data_root).get_split_dataset(dataset_name)
        self.task_type = split_dataset["task_type"]
        self.task_generator = TaskGenerator(
            split_data=split_dataset,
            n_feature_splits=n_splits,
            n_learnware_blocks=n_learnware_blocks,
            seed=seed,
        )
        self.seed = seed
        self.learnware_task_ids = self.task_generator.get_learnware_task_ids()
        self.user_task_ids = self.task_generator.get_all_user_task_ids()
        kinds = ["LabeledSpecification"]
        if self.task_type == "classification":
            kinds.append("LabeledSpecificationCLS")
        variant = (
            "noisy" if noise_enabled(self.learnware_label_noise_config) else "clean"
        )
        self.store = LearnwareStore(
            Path(artifact_dir) / dataset_name / variant, self.task_type, kinds
        )

    def prepare(self, reduced_set_size, cuda_idx):
        # Train all models before generating specifications, as in the paper runs.
        for task_id in self.learnware_task_ids:
            if self.store.model_path(task_id).is_file():
                continue
            task = self.get_learnware_task_dataset_by_id(task_id)
            y = perturb_labels(
                task["y_train"],
                task_id,
                self.learnware_label_noise_config,
                self.task_type,
            )
            if self.learnware_model_type == "lgb":
                model = train_lgb_model(task["X_train"], y, self.task_type)
            else:
                model = train_torch_mlp_model(
                    task["X_train"],
                    y,
                    self.task_type,
                    cuda_idx=cuda_idx,
                    seed=self.seed,
                )
            self.store.save_model(task_id, model)
            logger.info("Prepared model for {}/{}", self.dataset_name, task_id)
        for task_id in self.learnware_task_ids:
            if self.store.has_specifications(task_id):
                continue
            X = self.get_learnware_task_dataset_by_id(task_id)["X_train"]
            model = self.store.load_model(task_id, cuda_idx)
            if self.task_type == "classification":
                y_prediction = model.predict(X)
                fix_seed(self.seed)
                spec = LabeledSpecificationCLS(cuda_idx=cuda_idx)
                spec.generate_stat_spec_from_data(
                    X=X, y=y_prediction, K=reduced_set_size
                )
                self.store.save_specification(task_id, spec)
            fix_seed(self.seed)
            spec = LabeledSpecification(cuda_idx=cuda_idx)
            spec.generate_stat_spec_from_data(
                X=X, model=model, reduced_set_size=reduced_set_size
            )
            self.store.save_specification(task_id, spec)

    def get_task_type(self):
        return self.task_type

    def get_learnware_task_ids(self):
        return self.learnware_task_ids

    def get_user_task_ids(self):
        return self.user_task_ids

    def get_learnware_task_dataset_by_id(self, task_id):
        return self.task_generator.get_learnware_task_by_id(task_id)

    def get_user_task_dataset_by_id(self, task_id, n_mix):
        return self.task_generator.get_user_task_by_id(task_id, n_mix)

    def sample_labeled_data(self, X_train, y_train, n_samples, random_state):
        return self.task_generator.sample_labeled_data(
            X_train, y_train, n_samples, random_state
        )

    def get_learnware_feature_split_info(self):
        return self.task_generator.get_learnware_feature_split_info()

    def get_learnware_by_id(self, task_id, cuda_idx):
        if task_id not in self.learnware_task_ids:
            raise ValueError(f"Unknown learnware task: {task_id}")
        return self.store.load(task_id, cuda_idx)

    def evaluate(self, y_true, y_pred, model_classes):
        return evaluate_loss(self.task_type, y_true, y_pred, model_classes)
