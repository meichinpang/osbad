"""Tests for :mod:`osbad.database`.

Covers the label-handling helpers of :class:`BenchDB` and the per-cell
dataset loading against a small temporary DuckDB database. Plotting is out
of scope.
"""
import duckdb
import numpy as np
import pandas as pd
import pytest

import osbad.config as bconf
from osbad.database import BenchDB, load_unique_cell_index


@pytest.fixture
def benchdb(tmp_path, monkeypatch):
    """A BenchDB instance whose artifacts land in a temp directory."""
    monkeypatch.setattr(bconf, "PIPELINE_OUTPUT_DIR", tmp_path)
    return BenchDB(
        input_db_filepath=str(tmp_path / "missing.db"),
        cell_label="cellA",
    )


class TestDropLabels:
    """Tests for :meth:`BenchDB.drop_labels`."""

    def test_removes_outlier_column(self, benchdb, benchmark_dataframe):
        result = benchdb.drop_labels(benchmark_dataframe)
        assert "outlier" not in result.columns

    def test_filter_col_keeps_only_selected(self, benchdb, benchmark_dataframe):
        filter_col = ["cell_index", "cycle_index", "voltage"]
        result = benchdb.drop_labels(benchmark_dataframe, filter_col=filter_col)
        assert list(result.columns) == filter_col

    def test_row_count_preserved(self, benchdb, benchmark_dataframe):
        result = benchdb.drop_labels(benchmark_dataframe)
        assert len(result) == len(benchmark_dataframe)


class TestGetTrueOutlierCycleIndex:
    """Tests for :meth:`BenchDB.get_true_outlier_cycle_index`."""

    def test_returns_outlier_cycles(self, benchdb, benchmark_dataframe):
        result = benchdb.get_true_outlier_cycle_index(benchmark_dataframe)
        assert isinstance(result, np.ndarray)
        assert set(result) == {2}

    def test_no_outliers_returns_empty(self, benchdb, benchmark_dataframe):
        df = benchmark_dataframe.copy()
        df["outlier"] = 0
        result = benchdb.get_true_outlier_cycle_index(df)
        assert len(result) == 0


@pytest.fixture
def dataset_db(tmp_path):
    """A DuckDB file with rows of three cells, interleaved and unsorted."""
    df_dataset = pd.DataFrame({
        "cycle_index": [1, 1, 2, 1, 2, 3],
        "cell_index": ["cellB", "cellA", "cellB", "cellC", "cellA", "cellB"],
        "voltage": [3.1, 3.2, 3.3, 3.4, 3.5, 3.6],
        "outlier": [0, 0, 1, 0, 0, 0],
    })
    db_filepath = tmp_path / "dataset.db"
    with duckdb.connect(str(db_filepath)) as con:
        con.execute("CREATE TABLE df_train_dataset_sv AS SELECT * FROM df_dataset")
    return db_filepath, df_dataset


class TestLoadUniqueCellIndex:
    """Tests for :func:`osbad.database.load_unique_cell_index`."""

    def test_matches_unique_of_full_table(self, dataset_db):
        db_filepath, df_dataset = dataset_db
        cells = load_unique_cell_index(db_filepath, "df_train_dataset_sv")
        assert list(cells) == list(df_dataset["cell_index"].unique())


class TestLoadBenchmarkDataset:
    """Tests for :meth:`BenchDB.load_benchmark_dataset`."""

    def test_matches_filtering_the_full_table(
            self, dataset_db, tmp_path, monkeypatch):
        monkeypatch.setattr(bconf, "PIPELINE_OUTPUT_DIR", tmp_path)
        db_filepath, df_dataset = dataset_db
        df_cell = BenchDB(str(db_filepath), "cellB").load_benchmark_dataset(
            dataset_type="train")
        expected = df_dataset[df_dataset["cell_index"] == "cellB"]
        pd.testing.assert_frame_equal(
            df_cell, expected, check_dtype=False, check_index_type=False)

    def test_table_name_overrides_dataset_type(
            self, dataset_db, tmp_path, monkeypatch):
        monkeypatch.setattr(bconf, "PIPELINE_OUTPUT_DIR", tmp_path)
        db_filepath, df_dataset = dataset_db
        with duckdb.connect(str(db_filepath)) as con:
            con.execute(
                "ALTER TABLE df_train_dataset_sv RENAME TO df_tohoku_dataset")
        df_cell = BenchDB(str(db_filepath), "cellA").load_benchmark_dataset(
            table_name="df_tohoku_dataset")
        expected = df_dataset[df_dataset["cell_index"] == "cellA"]
        pd.testing.assert_frame_equal(
            df_cell, expected, check_dtype=False, check_index_type=False)

    def test_missing_cell_raises(self, dataset_db, tmp_path, monkeypatch):
        monkeypatch.setattr(bconf, "PIPELINE_OUTPUT_DIR", tmp_path)
        db_filepath, _ = dataset_db
        with pytest.raises(AssertionError, match="does not exist"):
            BenchDB(str(db_filepath), "cellZ").load_benchmark_dataset(
                dataset_type="train")
