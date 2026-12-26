import os
import random
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def _set_torch_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_torch_device(cuda_idx=0):
    if cuda_idx is not None and cuda_idx >= 0:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested for Torch MLP training, but torch.cuda is not "
                "available in the current environment. Use --device cpu in the experiment CLI."
            )
        return torch.device(f"cuda:{cuda_idx}")
    return torch.device("cpu")


class TabularMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_layer_sizes: Sequence[int] = (128, 64),
        dropout: float = 0.1,
    ):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_layer_sizes:
            layers.extend(
                [
                    nn.Linear(prev_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


@dataclass
class TorchMLPTrainingInfo:
    metric: str
    score: float
    best_val_loss: float
    epochs_trained: int
    device: str


class TorchMLPModel:
    def __init__(
        self,
        task_type,
        input_dim,
        output_dim,
        hidden_layer_sizes=(128, 64),
        dropout=0.1,
        cuda_idx=0,
    ):
        self.task_type = task_type
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_layer_sizes = tuple(hidden_layer_sizes)
        self.dropout = dropout
        self.cuda_idx = cuda_idx
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder() if task_type == "classification" else None
        self.model = TabularMLP(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_layer_sizes=self.hidden_layer_sizes,
            dropout=dropout,
        )
        self.classes_ = None
        self.training_info = None

    def _device(self):
        if (
            self.cuda_idx is not None
            and self.cuda_idx >= 0
            and torch.cuda.is_available()
            and self.cuda_idx >= torch.cuda.device_count()
        ):
            self.cuda_idx = 0
        return get_torch_device(self.cuda_idx)

    def _prepare_features_fit(self, X):
        X = self.imputer.fit_transform(X)
        X = self.scaler.fit_transform(X)
        return X.astype(np.float32)

    def _prepare_features_predict(self, X):
        X = self.imputer.transform(X)
        X = self.scaler.transform(X)
        return X.astype(np.float32)

    def _prepare_targets_fit(self, y):
        if self.task_type == "classification":
            y_encoded = self.label_encoder.fit_transform(y)
            self.classes_ = self.label_encoder.classes_
            return y_encoded.astype(np.int64)
        return np.asarray(y, dtype=np.float32).reshape(-1, 1)

    def fit(
        self,
        X,
        y,
        lr=5e-4,
        weight_decay=1e-4,
        batch_size=256,
        epochs=200,
        patience=20,
        val_size=0.2,
        seed=0,
        verbose=False,
    ):
        _set_torch_seed(seed)
        X = self._prepare_features_fit(X)
        y = self._prepare_targets_fit(y)

        stratify = None
        if self.task_type == "classification" and len(np.unique(y)) > 1:
            class_counts = np.bincount(y)
            if np.all(class_counts >= 2):
                stratify = y

        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=val_size,
            random_state=seed,
            shuffle=True,
            stratify=stratify,
        )

        device = self._device()
        self.model.to(device)
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        criterion = (
            nn.CrossEntropyLoss()
            if self.task_type == "classification"
            else nn.MSELoss()
        )

        X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
        X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(device)
        if self.task_type == "classification":
            y_train_tensor = torch.tensor(y_train, dtype=torch.long)
            y_val_tensor = torch.tensor(y_val, dtype=torch.long).to(device)
        else:
            y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
            y_val_tensor = torch.tensor(y_val, dtype=torch.float32).to(device)

        generator = torch.Generator()
        generator.manual_seed(seed)
        train_loader = DataLoader(
            TensorDataset(X_train_tensor, y_train_tensor),
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
        )

        best_val_loss = float("inf")
        best_state_dict = None
        epochs_without_improvement = 0
        epochs_trained = 0
        for epoch in range(epochs):
            self.model.train()
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                optimizer.zero_grad()
                output = self.model(batch_X)
                loss = criterion(output, batch_y)
                loss.backward()
                optimizer.step()

            self.model.eval()
            with torch.no_grad():
                val_output = self.model(X_val_tensor)
                val_loss = criterion(val_output, y_val_tensor).item()

            epochs_trained = epoch + 1
            if verbose:
                print(f"epoch={epochs_trained}, val_loss={val_loss:.6f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state_dict = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    break

        if best_state_dict is not None:
            self.model.load_state_dict(best_state_dict)
        self.model.to("cpu")
        self.model.eval()
        self.training_info = TorchMLPTrainingInfo(
            metric="accuracy" if self.task_type == "classification" else "rmse",
            score=float("nan"),
            best_val_loss=best_val_loss,
            epochs_trained=epochs_trained,
            device=str(device),
        )
        return self

    def _predict_output(self, X):
        X = self._prepare_features_predict(X)
        device = self._device()
        self.model.to(device)
        self.model.eval()
        outputs = []
        batch_size = 4096
        with torch.no_grad():
            for start in range(0, X.shape[0], batch_size):
                batch = torch.tensor(
                    X[start : start + batch_size], dtype=torch.float32, device=device
                )
                outputs.append(self.model(batch).detach().cpu())
        self.model.to("cpu")
        return torch.cat(outputs, dim=0).numpy()

    def predict_proba(self, X):
        if self.task_type != "classification":
            raise AttributeError("predict_proba is only available for classification.")
        logits = self._predict_output(X)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    def predict(self, X):
        output = self._predict_output(X)
        if self.task_type == "classification":
            labels = np.argmax(output, axis=1)
            return self.label_encoder.inverse_transform(labels)
        return output.reshape(-1)

    def evaluate(self, X, y):
        if self.task_type == "classification":
            score = accuracy_score(y, self.predict(X))
            metric = "accuracy"
        else:
            score = float(np.sqrt(mean_squared_error(y, self.predict(X))))
            metric = "rmse"
        if self.training_info is not None:
            self.training_info.metric = metric
            self.training_info.score = score
        return metric, score


def train_torch_mlp_model(
    X,
    y,
    task_type,
    save_path: Optional[str] = None,
    regenerate: bool = False,
    hidden_layer_sizes: Tuple[int, ...] = (128, 64),
    dropout: float = 0.1,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    epochs: int = 200,
    patience: int = 20,
    cuda_idx: int = 0,
    seed: int = 0,
    verbose: bool = False,
):
    if save_path is not None and os.path.exists(save_path) and not regenerate:
        return joblib.load(save_path)

    _set_torch_seed(seed)
    output_dim = len(np.unique(y)) if task_type == "classification" else 1
    model = TorchMLPModel(
        task_type=task_type,
        input_dim=X.shape[1],
        output_dim=output_dim,
        hidden_layer_sizes=hidden_layer_sizes,
        dropout=dropout,
        cuda_idx=cuda_idx,
    )
    model.fit(
        X,
        y,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        epochs=epochs,
        patience=patience,
        seed=seed,
        verbose=verbose,
    )

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(model, save_path)
    return model
