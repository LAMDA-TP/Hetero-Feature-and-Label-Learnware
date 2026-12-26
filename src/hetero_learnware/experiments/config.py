"""Validated, serializable experiment configuration (paths resolve from the YAML)."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import math
import yaml

CACHE_SCHEMA = 2

DEFAULTS = {
    "data": {"root": "../data", "datasets": []},
    "task": {
        "scenario": "feature",
        "type": "classification",
        "feature_blocks": 4,
        "learnware_blocks": 3,
        "user_blocks": 2,
        "learnware_classes": 2,
        "user_classes": 3,
        "labeled_samples": 100,
    },
    "learnware": {
        "model": "lgb",
        "specification": "cls",
        "reduced_set_size": 50,
        "user_reduced_set_size": 50,
        "noise": {
            "type": "none",
            "rate": 0.0,
            "std": 0.0,
            "seed": 0,
            "polluted_ratio": 1.0,
        },
    },
    "market": {
        "lr": 0.001,
        "weight_decay": 0.00001,
        "epochs": 300,
        "architecture": {"hidden_dim": 32, "subspace_dim": 16},
        "loss_weights": {
            "weight_cont": 100.0,
            "weight_cont_supervised": 0.0,
            "weight_rec": 1.0,
            "weight_supervised": 1.0,
            "weight_robust_supervised": None,
            "use_weight": True,
        },
        "supervised_loss_type": "standard",
        "robust_supervised_tau": 1.0,
        "robust_supervised_delta": 0.8,
        "robust_supervised_use_reliability": True,
        "mmd_calculator_paras": {"num_bins": 10, "cond_mmd_coef": 1},
    },
    "reuse": {"strategy": "single", "top_k": 2},
    "experiment": {
        "name": "example",
        "seed": 0,
        "repeats": 5,
        "device": "cpu",
        "threads": 1,
        "output_dir": "../outputs",
        "reuse_market": False,
    },
}


def merge(base, override, prefix=""):
    result = deepcopy(base)
    if not isinstance(override, dict):
        raise ValueError(f"{prefix or 'config'} must be a mapping")
    for key, value in override.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key: {prefix}{key}")
        result[key] = (
            merge(base[key], value, prefix + key + ".")
            if isinstance(base[key], dict)
            else value
        )
    return result


def load_configs(filename, device=None, dataset=None, user_classes=None):
    """Expand explicit user-task groups, validate, then select requested runs."""
    file = Path(filename).resolve()
    supplied = yaml.safe_load(file.read_text()) or {}
    if not isinstance(supplied, dict):
        raise ValueError("config must be a mapping")
    grouped = "user_tasks" in supplied
    groups = supplied.pop("user_tasks", None)
    if not grouped:
        configs = [_resolve_config(supplied, file, device)]
    else:
        if supplied.get("task", {}).get("scenario") != "feature_label":
            raise ValueError("user_tasks requires the feature_label scenario")
        if "datasets" in supplied.get("data", {}) or "user_classes" in supplied.get(
            "task", {}
        ):
            raise ValueError(
                "With user_tasks, put datasets and user_classes only in each group"
            )
        if not isinstance(groups, list) or not groups:
            raise ValueError("user_tasks must be a nonempty list")
        configs, seen = [], set()
        for group in groups:
            if not isinstance(group, dict) or set(group) != {
                "user_classes",
                "datasets",
            }:
                raise ValueError(
                    "Each user_tasks group requires only user_classes and datasets"
                )
            count = group["user_classes"]
            if type(count) is not int or count < 2 or count in seen:
                raise ValueError(
                    "user_tasks class counts must be distinct integers >= 2"
                )
            seen.add(count)
            item = deepcopy(supplied)
            item.setdefault("data", {})["datasets"] = group["datasets"]
            item["task"]["user_classes"] = count
            exp = item.setdefault("experiment", {})
            exp[
                "name"
            ] = f"{exp.get('name', DEFAULTS['experiment']['name'])}_user{count}"
            configs.append(_resolve_config(item, file, device))
    if user_classes is not None:
        if type(user_classes) is not int or user_classes < 2:
            raise ValueError("--user-classes must be an integer >= 2")
        if any(c["task"]["scenario"] != "feature_label" for c in configs):
            raise ValueError("--user-classes is only supported for feature_label")
        configs = [c for c in configs if c["task"]["user_classes"] == user_classes]
    if dataset is not None:
        configs = [c for c in configs if dataset in c["data"]["datasets"]]
        for c in configs:
            c["data"]["datasets"] = [dataset]
    if not configs:
        raise ValueError(
            "No configured experiment matches the requested dataset/user classes; use an exact dataset name from the YAML"
        )
    return configs


def _resolve_config(supplied, file, device):
    base = deepcopy(DEFAULTS)
    if supplied.get("task", {}).get("scenario") == "feature_label":
        base["market"]["epochs"] = 200
        base["market"]["loss_weights"].update(
            weight_cont=1.0, weight_cont_supervised=0.1
        )
        base["reuse"].update(strategy="classwise", top_k=3)
        base["experiment"]["repeats"] = 3
    config = merge(base, supplied)
    if device is not None:
        config["experiment"]["device"] = device
    for section, key in [("data", "root"), ("experiment", "output_dir")]:
        path = Path(config[section][key]).expanduser()
        config[section][key] = str(
            (file.parent / path).resolve() if not path.is_absolute() else path.resolve()
        )
    validate(config)
    return config


def validate(c):
    task, lw, reuse, exp = (c[k] for k in ("task", "learnware", "reuse", "experiment"))
    if task["scenario"] not in {"feature", "feature_label"} or task["type"] not in {
        "classification",
        "regression",
    }:
        raise ValueError("Invalid task scenario or type")
    if not isinstance(c["data"]["datasets"], list) or not c["data"]["datasets"]:
        raise ValueError("data.datasets must be a nonempty list")
    for name in c["data"]["datasets"] + [exp["name"]]:
        if (
            not isinstance(name, str)
            or not name
            or name in {".", ".."}
            or "/" in name
            or "\\" in name
        ):
            raise ValueError(
                "Dataset and experiment names must be simple names, not paths"
            )
    if lw["specification"] not in {"cls", "unify"}:
        raise ValueError("learnware.specification must be cls or unify")
    if task["type"] == "regression" and lw["specification"] != "unify":
        raise ValueError("Regression requires the unify specification")
    if lw["model"] not in {"lgb", "mlp"}:
        raise ValueError("learnware.model must be lgb or mlp")
    if task["scenario"] == "feature_label":
        if (
            task["type"] != "classification"
            or lw["specification"] != "cls"
            or lw["model"] != "lgb"
        ):
            raise ValueError(
                "feature_label requires classification, cls specifications and lgb models"
            )
        strategies = {"classwise", "classwise_topk"}
    else:
        strategies = {"single", "average"}
    if reuse["strategy"] not in strategies:
        raise ValueError(f"reuse.strategy must be one of {sorted(strategies)}")
    positive = [
        task["feature_blocks"],
        task["learnware_blocks"],
        task["user_blocks"],
        task["labeled_samples"],
        task["user_classes"],
        lw["reduced_set_size"],
        lw["user_reduced_set_size"],
        reuse["top_k"],
        exp["repeats"],
        exp["threads"],
        c["market"]["epochs"],
    ]
    if any(type(v) is not int or v < 1 for v in positive):
        raise ValueError("Counts, sizes, epochs and repeats must be positive integers")
    if task["learnware_blocks"] >= task["feature_blocks"]:
        raise ValueError("task.learnware_blocks must be less than task.feature_blocks")
    max_user_blocks = task["feature_blocks"] - (
        2 if task["scenario"] == "feature" else 0
    )
    if task["user_blocks"] > max_user_blocks:
        raise ValueError(
            f"For {task['scenario']}, task.user_blocks must be at most {max_user_blocks}"
        )
    if task["scenario"] == "feature_label" and task["user_classes"] < 2:
        raise ValueError("task.user_classes must be at least 2")
    if task["learnware_classes"] is not None and (
        type(task["learnware_classes"]) is not int or task["learnware_classes"] < 2
    ):
        raise ValueError("task.learnware_classes must be null or an integer >= 2")
    if type(exp["seed"]) is not int or exp["seed"] < 0:
        raise ValueError("experiment.seed must be a nonnegative integer")
    device = exp["device"]
    if device != "cpu" and not (
        isinstance(device, str) and device.startswith("cuda:") and device[5:].isdigit()
    ):
        raise ValueError("experiment.device must be cpu or cuda:N")
    allowed_loss = {
        "standard",
        "robust_kl" if task["type"] == "classification" else "robust_huber",
    }
    if c["market"]["supervised_loss_type"] not in allowed_loss:
        raise ValueError(f"supervised_loss_type must be one of {sorted(allowed_loss)}")
    noise = lw["noise"]
    allowed_noise = {
        "none",
        "symmetric_flip" if task["type"] == "classification" else "gaussian",
    }
    if (
        noise["type"] not in allowed_noise
        or not 0 <= noise["rate"] < 1
        or noise["std"] < 0
        or not 0 <= noise["polluted_ratio"] <= 1
    ):
        raise ValueError("Invalid label noise configuration")
    if len(set(c["data"]["datasets"])) != len(c["data"]["datasets"]):
        raise ValueError("data.datasets contains duplicate names")
    for key in ["hidden_dim", "subspace_dim"]:
        if (
            type(c["market"]["architecture"][key]) is not int
            or c["market"]["architecture"][key] < 1
        ):
            raise ValueError("Architecture dimensions must be positive integers")
    for key in ["lr", "robust_supervised_tau", "robust_supervised_delta"]:
        value = c["market"][key]
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"market.{key} must be finite and positive")
    for key, value in c["market"]["loss_weights"].items():
        if value is not None and (
            not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
        ):
            raise ValueError(f"Loss weight {key} must be finite and nonnegative")
    if task["learnware_blocks"] == 1 and any(
        (c["market"]["loss_weights"][key] or 0) > 0
        for key in ["weight_cont", "weight_cont_supervised"]
    ):
        raise ValueError(
            "Contrastive loss requires task.learnware_blocks >= 2; "
            "set both weight_cont and weight_cont_supervised to 0 for one block"
        )
    if type(exp["reuse_market"]) is not bool:
        raise ValueError("experiment.reuse_market must be a boolean")
    if (
        not math.isfinite(noise["std"])
        or type(noise["seed"]) is not int
        or noise["seed"] < 0
    ):
        raise ValueError(
            "Noise standard deviation must be finite and its seed nonnegative"
        )
    if "length_of_stay" in c["data"]["datasets"]:
        raise ValueError(
            "The 'length_of_stay' dataset is excluded because its original "
            "training and test sets overlap."
        )


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]


def artifact_key(c):
    return fingerprint(
        {
            "schema": CACHE_SCHEMA,
            "data": c["data"],
            "task": {
                k: c["task"][k]
                for k in [
                    "scenario",
                    "type",
                    "feature_blocks",
                    "learnware_blocks",
                    "learnware_classes",
                ]
            },
            "learnware": {
                k: v for k, v in c["learnware"].items() if k != "user_reduced_set_size"
            },
            "seed": c["experiment"]["seed"],
        }
    )


def training_args(c):
    args = deepcopy(c["market"])
    # MMD settings belong to recommendation, not subspace training.
    args.pop("mmd_calculator_paras")
    args["rkme_for_training"] = (
        "LabeledSpecificationCLS"
        if c["learnware"]["specification"] == "cls"
        else "LabeledSpecification"
    )
    return args


def matching_args(overrides=None):
    args = {"gamma": 0.1, **DEFAULTS["market"]["mmd_calculator_paras"]}
    if overrides is not None:
        args.update(overrides)
    return args
