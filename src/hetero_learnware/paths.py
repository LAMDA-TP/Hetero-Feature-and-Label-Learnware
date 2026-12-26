"""Explicit experiment locations; constructing paths creates no directories."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentPaths:
    data_root: Path
    artifact_dir: Path
    run_dir: Path
