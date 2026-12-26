"""Build and verify reusable learnware artifacts, independent of market training."""
import hashlib
import json
from pathlib import Path
from .config import artifact_key, CACHE_SCHEMA
from hetero_learnware.data.artifacts import FileLock
from .results import write_json


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def data_fingerprints(c):
    result = {}
    for dataset in c["data"]["datasets"]:
        for name in ["X.npy.gz", "y.npy.gz", "split_indeces.npy.gz", "metadata.json"]:
            rel = dataset + "/" + name
            path = Path(c["data"]["root"]) / rel
            if not path.is_file():
                raise FileNotFoundError(f"Missing dataset file: {path}. See README.md.")
            result[rel] = sha256(path)
    return result


def artifact_dir(c):
    return Path(c["experiment"]["output_dir"]) / "artifacts" / artifact_key(c)


def benchmark(c, dataset, paths, noisy=False):
    from hetero_learnware.data.feature import LearnwareBenchmark
    from hetero_learnware.data.feature_label import LearnwareBenchmarkCLS
    from hetero_learnware.data.noise import normalize_noise

    t, lw = c["task"], c["learnware"]
    if t["scenario"] == "feature":
        noise = (
            normalize_noise(lw["noise"], include_polluted_ratio=True) if noisy else None
        )
        return LearnwareBenchmark(
            dataset,
            data_root=paths.data_root,
            artifact_dir=paths.artifact_dir,
            n_splits=t["feature_blocks"],
            n_learnware_blocks=t["learnware_blocks"],
            seed=c["experiment"]["seed"],
            learnware_label_noise_config=noise,
            learnware_model_type=lw["model"],
        )
    noise = {k: v for k, v in lw["noise"].items() if k != "polluted_ratio"}
    return LearnwareBenchmarkCLS(
        dataset,
        data_root=paths.data_root,
        artifact_dir=paths.artifact_dir,
        n_feature_blocks_total=t["feature_blocks"],
        n_feature_blocks_learnware=t["learnware_blocks"],
        n_class_learnware=t["learnware_classes"],
        random_seed=c["experiment"]["seed"],
        learnware_label_noise_config=noise,
        bad_learnware_ratio=lw["noise"]["polluted_ratio"],
    )


def prepare(c, device, paths):
    root = paths.artifact_dir
    root.parent.mkdir(parents=True, exist_ok=True)
    # One lock covers models, specifications and the completion manifest.
    with FileLock(root.parent / (root.name + ".lock")):
        fingerprints = data_fingerprints(c)
        marker = root / "prepared.json"
        if marker.exists():
            verify(c)
            return root
        root.mkdir(parents=True, exist_ok=True)
        pending = root / "preparing.json"
        if pending.exists() and json.loads(pending.read_text())["data"] != fingerprints:
            raise ValueError(
                "Dataset changed during an incomplete preparation. Use a new output directory."
            )
        write_json(pending, {"data": fingerprints})
        for dataset in c["data"]["datasets"]:
            noise = c["learnware"]["noise"]
            variants = [False]
            if c["task"]["scenario"] == "feature" and noise["type"] != "none":
                variants = [False, True] if noise["polluted_ratio"] < 1 else [True]
            for noisy in variants:
                b = benchmark(c, dataset, paths, noisy=noisy)
                if b.task_type != c["task"]["type"]:
                    raise ValueError(f"Configured task type does not match {dataset}")
                b.prepare(c["learnware"]["reduced_set_size"], device)
        files = {
            str(p.relative_to(root)): sha256(p)
            for p in sorted(root.rglob("*"))
            if p.is_file() and p not in {marker, pending}
        }
        write_json(
            marker,
            {
                "schema": CACHE_SCHEMA,
                "data": fingerprints,
                "files": files,
                "artifact_key": artifact_key(c),
            },
        )
        pending.unlink()
    return root


def verify(c):
    root = artifact_dir(c)
    marker = root / "prepared.json"
    if not marker.exists():
        raise FileNotFoundError(
            "Matching learnware cache is missing. Run hetero-learnware prepare --config <same-config> first."
        )
    recorded = json.loads(marker.read_text())
    if recorded.get("schema") != CACHE_SCHEMA:
        raise ValueError("Unsupported cache format. Run prepare with the current code.")
    if recorded["data"] != data_fingerprints(c):
        raise ValueError(
            "Dataset contents changed since preparation. Use a new output directory and prepare again."
        )
    for rel, digest in recorded["files"].items():
        path = root / rel
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(
                f"Prepared artifact is missing or changed: {path}. Prepare in a new output directory."
            )
    return root
