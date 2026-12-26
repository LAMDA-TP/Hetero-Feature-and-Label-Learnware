"""Configure one run, dispatch its scenario, and persist comparable metrics."""
import json
import platform
from pathlib import Path
from importlib.metadata import version
from hetero_learnware.paths import ExperimentPaths
from .feature import run_feature
from .feature_label import run_feature_label
from .config import fingerprint, CACHE_SCHEMA
from .prepare import artifact_dir, verify, sha256
from .results import records, summarize, write_json


def activate(c):
    import torch

    exp = c["experiment"]
    device = -1 if exp["device"] == "cpu" else int(exp["device"].split(":")[1])
    if device >= 0 and (
        not torch.cuda.is_available() or device >= torch.cuda.device_count()
    ):
        raise ValueError(f"Requested device {exp['device']} is unavailable")
    torch.set_num_threads(exp["threads"])
    identity = json.loads(json.dumps(c))
    identity["experiment"].pop("reuse_market")
    root = (
        Path(exp["output_dir"])
        / exp["name"]
        / fingerprint({"schema": CACHE_SCHEMA, "config": identity})
    )
    paths = ExperimentPaths(Path(c["data"]["root"]), artifact_dir(c), root)
    return paths, device


def run(c, paths, device):
    verify(c)
    root = paths.run_dir
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "config.json", c)
    versions = {
        name: version(name)
        for name in [
            "numpy",
            "pandas",
            "scipy",
            "scikit-learn",
            "torch",
            "lightgbm",
            "learnware",
        ]
    }
    source_root = Path(__file__).resolve().parents[1]
    source_hashes = {
        str(p.relative_to(source_root)): sha256(p)
        for p in sorted(source_root.rglob("*.py"))
    }
    write_json(
        root / "environment.json",
        {
            "python": platform.python_version(),
            "packages": versions,
            "device": c["experiment"]["device"],
            "seed": c["experiment"]["seed"],
            "source_version": version("hetero-learnware"),
            "source_hashes": source_hashes,
        },
    )
    rows = []
    execute = run_feature if c["task"]["scenario"] == "feature" else run_feature_label
    for dataset in c["data"]["datasets"]:
        values = execute(c, dataset, device, paths)
        rows.extend(
            records(
                dataset,
                "accuracy" if c["task"]["type"] == "classification" else "rmse",
                values,
                c["experiment"]["seed"],
            )
        )
    write_json(root / "metrics.json", rows)
    summarize(root)
    return root
