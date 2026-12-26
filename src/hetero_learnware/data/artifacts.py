"""Direct model/specification storage and a lock for experiment preparation."""
import fcntl
from pathlib import Path

import joblib
from learnware.learnware import Learnware
from learnware.model import BaseModel
from learnware.specification import Specification

from hetero_learnware.specifications import (
    LabeledSpecification,
    LabeledSpecificationCLS,
)


class FileLock:
    def __init__(self, lock_path):
        self.lock_path = lock_path
        self.lock_file = None

    def __enter__(self):
        self.lock_file = open(self.lock_path, "w")
        fcntl.flock(self.lock_file, fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        fcntl.flock(self.lock_file, fcntl.LOCK_UN)
        self.lock_file.close()


class LearnwareModel(BaseModel):
    """Adapt a trained tabular model to the Learnware prediction interface."""

    def __init__(self, model, task_type):
        input_dim = getattr(model, "n_features_in_", None)
        if input_dim is None:
            input_dim = model.input_dim
        output_dim = len(model.classes_) if task_type == "classification" else 1
        super().__init__(input_shape=(input_dim,), output_shape=(output_dim,))
        self.model = model
        self.task_type = task_type

    def predict(self, X):
        if self.task_type == "classification":
            return self.model.predict_proba(X)
        return self.model.predict(X)


class LearnwareStore:
    """Store one model and its specifications in each task directory.

    The experiment fingerprint identifies the data, split, model and noise
    parameters. No model copies, generated Python modules or archives are needed.
    """

    def __init__(self, root, task_type, specification_types):
        self.root = Path(root)
        self.task_type = task_type
        self.specification_types = specification_types

    def model_path(self, task_id):
        return self.root / str(task_id) / "model.joblib"

    def specification_path(self, task_id, specification_type):
        return self.root / str(task_id) / (specification_type + ".json")

    def save_model(self, task_id, model):
        path = self.model_path(task_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        joblib.dump(model, temp)
        temp.replace(path)

    def load_model(self, task_id, cuda_idx):
        model = joblib.load(self.model_path(task_id))
        if hasattr(model, "cuda_idx"):
            model.cuda_idx = cuda_idx
        return model

    def has_specifications(self, task_id):
        return all(
            self.specification_path(task_id, kind).is_file()
            for kind in self.specification_types
        )

    def save_specification(self, task_id, specification):
        path = self.specification_path(task_id, specification.type)
        temp = path.with_suffix(".tmp")
        specification.save(str(temp))
        temp.replace(path)

    def load(self, task_id, cuda_idx):
        classes = {
            "LabeledSpecification": LabeledSpecification,
            "LabeledSpecificationCLS": LabeledSpecificationCLS,
        }
        specifications = {}
        for kind in self.specification_types:
            path = self.specification_path(task_id, kind)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing specification: {path}. Run prepare first."
                )
            specification = classes[kind](cuda_idx=cuda_idx)
            specification.load(str(path))
            specifications[kind] = specification
        return Learnware(
            id=str(task_id),
            model=LearnwareModel(self.load_model(task_id, cuda_idx), self.task_type),
            specification=Specification(stat_spec=specifications),
            learnware_dirpath=str(self.root / str(task_id)),
        )
