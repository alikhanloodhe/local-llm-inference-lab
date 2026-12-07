"""Skeleton checks: the package imports and the expected layout exists."""

import importlib
from pathlib import Path

from lab import cli

ROOT = Path(__file__).resolve().parents[1]


def test_subpackages_import():
    for name in cli.SUBPACKAGES:
        importlib.import_module(f"lab.{name}")


def test_cli_info_runs(capsys):
    assert cli.main(["info"]) == 0
    assert "local-llm-inference-lab" in capsys.readouterr().out


def test_repo_layout():
    for d in ["configs/experiments", "datasets/manifests", "results/runs", "reports/pilot", "docs"]:
        assert (ROOT / d).is_dir(), d
    assert (ROOT / "configs/models.yaml").is_file()
    assert (ROOT / "docs/DESIGN.md").is_file()
