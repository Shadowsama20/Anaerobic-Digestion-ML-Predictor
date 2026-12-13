"""End-to-end checks that never touch the repository's data/ or models/ folders."""
import pandas as pd
import pytest

import app
from scripts import generate_data
from src import train

COLUMNS = [*train.FEATURES, train.TARGET]


def test_generated_data_is_reproducible_and_in_range():
    first, second = generate_data.generate(), generate_data.generate()
    pd.testing.assert_frame_equal(first, second)
    assert list(first.columns) == COLUMNS
    assert len(first) == generate_data.N_ROWS
    assert first["pH_level"].between(6.5, 8.0).all()
    assert first["temperature_C"].between(30, 55).all()
    assert first["organic_loading_rate"].between(1.0, 4.0).all()
    assert first["retention_time_days"].between(15, 40).all()
    assert (first[train.TARGET] >= 0).all()


def test_main_writes_csv(tmp_path):
    output = tmp_path / "nested" / "waste_metrics.csv"
    generate_data.main(output)
    assert list(pd.read_csv(output).columns) == COLUMNS


def test_training_learns_the_synthetic_relationship(tmp_path):
    data_path, model_path = tmp_path / "data.csv", tmp_path / "models" / "rf.joblib"
    generate_data.main(data_path)
    summary = train.train(data_path, model_path)
    assert model_path.is_file()
    assert (summary["train_rows"], summary["test_rows"]) == (160, 40)
    assert summary["r2"] > 0.7
    assert summary["cv_r2_mean"] > 0.7
    assert sum(summary["importances"].values()) == pytest.approx(1.0)


def test_training_without_data_explains_next_step(tmp_path):
    with pytest.raises(FileNotFoundError, match="generate_data.py"):
        train.train(tmp_path / "missing.csv", tmp_path / "rf.joblib")


def test_app_predicts_with_trained_model(tmp_path, monkeypatch):
    data_path, model_path = tmp_path / "data.csv", tmp_path / "rf.joblib"
    generate_data.main(data_path)
    train.train(data_path, model_path)
    monkeypatch.setattr(app, "MODEL_PATH", model_path)
    app.load_model.cache_clear()
    try:
        near_optimum = app.predict(7.2, 38, 2.0, 35)
        acidic_hot = app.predict(6.5, 55, 4.0, 15)
    finally:
        app.load_model.cache_clear()
    assert isinstance(near_optimum, float)
    assert near_optimum > acidic_hot


def test_app_without_model_explains_next_step(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "MODEL_PATH", tmp_path / "missing.joblib")
    app.load_model.cache_clear()
    try:
        with pytest.raises(FileNotFoundError, match="src/train.py"):
            app.predict(7.2, 38, 2.5, 25)
    finally:
        app.load_model.cache_clear()
