"""Label-noise settings shared by data preparation and experiment runners."""
import numpy as np


def normalize_noise(
    config=None, *, classification_only=False, include_polluted_ratio=False
):
    config = config or {}
    kind = config.get("type", "none")
    rate = float(config.get("rate", 0.0))
    std = float(config.get("std", 0.0))
    seed = int(config.get("seed", 0))
    ratio = float(config.get("polluted_ratio", 1.0))
    if include_polluted_ratio and not 0 <= ratio <= 1:
        raise ValueError("learnware.noise.polluted_ratio must be in [0, 1].")
    allowed = {None, "none", "symmetric_flip"}
    if not classification_only:
        allowed.add("gaussian")
    if kind not in allowed:
        raise ValueError(f"Unsupported learnware label noise type: {kind}")

    result = {"type": "none", "rate": 0.0, "std": 0.0, "seed": seed}
    if kind == "symmetric_flip" and rate > 0:
        if rate >= 1:
            raise ValueError("learnware.noise.rate must be in [0, 1).")
        result.update(type=kind, rate=rate)
    elif kind == "gaussian" and std > 0:
        result.update(type=kind, std=std)
    if include_polluted_ratio and noise_enabled(result) and ratio != 1.0:
        result["polluted_ratio"] = ratio
    return result


def noise_enabled(config):
    return config is not None and config.get("type") != "none"


def polluted_ratio(config):
    return float(config.get("polluted_ratio", 1.0)) if noise_enabled(config) else 0.0


def sample_polluted_ids(learnware_task_ids, config):
    """Select noisy learnwares for the feature-only scenario.

    Label-heterogeneous markets keep their dataset-dependent selection in
    LearnwareBenchmarkCLS; its rounding and random seed are different.
    """
    n_learnwares = len(learnware_task_ids)
    n_polluted = int(np.floor(n_learnwares * polluted_ratio(config) + 0.5))
    n_polluted = max(0, min(n_learnwares, n_polluted))
    if n_polluted == 0:
        return []
    rng = np.random.default_rng(int(config.get("seed", 0)))
    selected_indices = rng.choice(n_learnwares, size=n_polluted, replace=False)
    selected_ids = [learnware_task_ids[int(idx)] for idx in selected_indices]
    return sorted(idx.item() if hasattr(idx, "item") else idx for idx in selected_ids)


def perturb_labels(y_train, task_id, config, task_type):
    """Apply noise with the original per-learnware random stream."""
    if not noise_enabled(config):
        return y_train
    rng = np.random.default_rng(config["seed"] + int(task_id))
    if config["type"] == "symmetric_flip" and task_type == "classification":
        classes = np.unique(y_train)
        if len(classes) <= 1:
            return y_train
        y_noisy = y_train.copy()
        flip_mask = rng.random(len(y_noisy)) < config["rate"]
        for idx in np.where(flip_mask)[0]:
            y_noisy[idx] = rng.choice(classes[classes != y_noisy[idx]])
    elif config["type"] == "gaussian" and task_type == "regression":
        y_noisy = y_train + rng.normal(0.0, config["std"], size=y_train.shape)
    else:
        raise ValueError(f"Noise {config['type']} is incompatible with {task_type}.")
    return y_noisy.astype(y_train.dtype, copy=False)
