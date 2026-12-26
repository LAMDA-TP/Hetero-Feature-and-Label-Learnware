"""One result schema for both experimental scenarios."""
import csv
import json
from pathlib import Path
import numpy as np


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temp.replace(path)


def records(dataset, metric, values, seed):
    rows = []
    for output, scores in values.items():
        a = np.asarray(scores, dtype=float)
        if a.ndim != 2 or not np.isfinite(a).all():
            raise ValueError(f"Invalid metric array for {dataset}/{output}: {a.shape}")
        for task, task_scores in enumerate(a):
            for repeat, value in enumerate(task_scores):
                rows.append(
                    dict(
                        dataset=dataset,
                        metric=metric,
                        output=output,
                        task=task,
                        repeat=repeat,
                        sample_seed=seed + repeat,
                        value=float(value),
                    )
                )
    return rows


def summarize(run_dir):
    run_dir = Path(run_dir)
    rows = json.loads((run_dir / "metrics.json").read_text())
    groups = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["metric"], row["output"]), []).append(
            row
        )
    summary = []
    for (dataset, metric, output), group in sorted(groups.items()):
        repeats = {}
        for row in group:
            repeats.setdefault(row["repeat"], []).append(row["value"])
        repeat_means = [np.mean(v) for v in repeats.values()]
        summary.append(
            dict(
                dataset=dataset,
                metric=metric,
                output=output,
                mean=float(np.mean(repeat_means)),
                std=float(np.std(repeat_means)),
                evaluations=len(group),
            )
        )
    write_json(run_dir / "summary.json", summary)
    with (run_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["dataset", "metric", "output", "mean", "std", "evaluations"]
        )
        writer.writeheader()
        writer.writerows(summary)
    return summary
