"""All plot inputs/outputs are synthetic and confined to temporary directories."""

from pathlib import Path

import pytest

from conftest import synthetic_episode
from highway_rl.plots import generate_figures
from highway_rl.results import EPISODE_SCHEMA, read_csv, write_csv


def plot_records():
    return [synthetic_episode(treatment=treatment, seed=seed) for treatment in ("M0", "M1", "M2") for seed in (11, 22)]


def test_synthetic_csv_plot_outputs_and_labels(tmp_path, monkeypatch):
    final = plot_records()
    validation = [{**row, "evaluation_split": "validation", "scenario_seed": 101} for row in final]
    path = tmp_path / "SYNTHETIC_final.csv"
    write_csv(path, final, EPISODE_SCHEMA)
    from matplotlib.axes import Axes
    labels = []
    original = Axes.set_ylabel
    def capture(self, label, *args, **kwargs):
        labels.append(label)
        return original(self, label, *args, **kwargs)
    monkeypatch.setattr(Axes, "set_ylabel", capture)
    paths = generate_figures(read_csv(path, EPISODE_SCHEMA), validation, tmp_path / "SYNTHETIC_figures")
    assert len(paths) == 3 and all(path.is_file() and path.stat().st_size > 100 for path in paths)
    assert "Low TTC / eligible-leader samples" in labels
    assert "Collision episodes / all episodes" in labels
    with pytest.raises(FileExistsError):
        generate_figures(final, validation, tmp_path / "SYNTHETIC_figures")


def test_bad_plot_inputs_fail_before_output_creation(tmp_path):
    with pytest.raises(ValueError):
        generate_figures([], [], tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_plot_module_has_no_train_evaluate_imports():
    import ast
    from highway_rl import plots
    tree = ast.parse(Path(plots.__file__).read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.ImportFrom) and node.module in ("train", "evaluate") for node in ast.walk(tree))
